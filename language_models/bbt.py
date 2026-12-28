# Adapted from Black-Box-Tuning (https://github.com/txsun1997/Black-Box-Tuning).
# Copyright (c) 2022 Tianxiang Sun, MIT License. The notice also covers utils.py, dataloaders/, and metrics/.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import copy
import random

import torch
import argparse
import numpy as np
from fastNLP import cache_results, Tester, DataSet
from transformers import (
    RobertaConfig,
    RobertaTokenizer,
)
from models.modeling_roberta import RobertaForMaskedLM
from utils import hinge_loss
from sklearn.metrics import f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", default='roberta-large',
                    choices=['roberta-base', 'roberta-large'], type=str)
parser.add_argument("--task_name", default='sst2', type=str)
parser.add_argument("--n_prompt_tokens", default=50, type=int)
parser.add_argument("--intrinsic_dim", default=500, type=int)
parser.add_argument("--k_shot", default=16, type=int)
parser.add_argument("--batch_size", default=32, type=int)
parser.add_argument("--budget", default=8000, type=int)
parser.add_argument("--sigma", default=1, type=float)
parser.add_argument("--alpha", default=1, type=float)
parser.add_argument("--print_every", default=50, type=int)
parser.add_argument("--eval_every", default=100, type=int)
parser.add_argument("--device", default='cuda:0', type=str)
parser.add_argument("--alg", default='TruncatedOnePlusOne', type=str, choices=['TruncatedOnePlusOne'],
                    help='Optimization algorithm: truncated Riemannian (1+1)-ES (GeoES)')
parser.add_argument("--manifold", default='direction_magnitude', type=str, 
                    choices=['euclidean', 'direction_magnitude'],
                    help='Manifold constraint: euclidean (no constraint) or direction_magnitude (r*u with u on sphere)')
parser.add_argument("--truncation_radius", default=1e8, type=float,
                    help='Truncation radius R for the truncated (1+1)-ES')
parser.add_argument("--init_log_magnitude", default=5.0, type=float,
                    help='Initial log magnitude (log_r) for DirectionMagnitudeManifold (default: 5.0)')
parser.add_argument("--random_proj", default='normal', type=str)
parser.add_argument("--seed", default=42, type=int)
parser.add_argument("--loss_type", default='ce', type=str)
parser.add_argument("--cat_or_add", default='add', type=str)
parser.add_argument(
    "--inference_framework",
    default='pt',
    type=str,
    help='''Which inference framework to use. 
         Currently supports `pt` and `ort`, standing for pytorch and Microsoft onnxruntime respectively'''
)
parser.add_argument(
    "--onnx_model_path",
    default=None,
    type=str,
    help='Path to your onnx model.'
)
args = parser.parse_args()

# below are free hyper-params
model_name = args.model_name
from dataloaders.dataloader import SST2Loader, AGNewsLoader, YelpPLoader, DBPediaLoader, RTELoader, MRPCLoader, SNLILoader
from metrics.metrics import SST2Metric, AGNewsMetric, YelpPMetric, DBPediaMetric, RTEMetric, MRPCMetric, SNLIMetric

task_name = args.task_name
n_prompt_tokens = args.n_prompt_tokens
intrinsic_dim = args.intrinsic_dim
k_shot = args.k_shot
batch_size = args.batch_size
budget = args.budget
sigma = args.sigma
alpha = args.alpha

device = args.device
alg = args.alg
manifold_type = args.manifold
truncation_radius = args.truncation_radius
random_proj = args.random_proj
seed = args.seed
loss_type = args.loss_type
print_every = args.print_every
eval_every = args.eval_every
cat_or_add = args.cat_or_add
inference_framework = args.inference_framework
onnx_model_path = args.onnx_model_path

if inference_framework not in ['pt', 'ort']:
    raise ValueError(f'inference_framework only supports "pt", "ort", got `{inference_framework}` instead.')
if inference_framework == 'ort':
    assert onnx_model_path is not None, 'Path to onnx model is required, got None instead.'
    assert os.path.exists(onnx_model_path), f'In valid onnx model path `{onnx_model_path}`'

# fixed hyper-params
if cat_or_add == 'add':
    init_prompt_path = None


def get_manifold(manifold_type, dim, init_log_r=1.0):
    """Factory function to create manifold objects."""
    if manifold_type == 'euclidean':
        return EuclideanManifold(dim)
    elif manifold_type == 'direction_magnitude':
        return DirectionMagnitudeManifold(dim, init_log_r=init_log_r)
    else:
        raise ValueError(f'Unknown manifold: {manifold_type}. Choose from [euclidean, direction_magnitude]')


class Manifold:
    """Base class for manifolds."""
    def __init__(self, dim):
        self.dim = dim
    
    def random_point(self):
        """Generate a random point on the manifold."""
        raise NotImplementedError
    
    def project_to_tangent(self, x, v):
        """Project vector v to tangent space at x."""
        raise NotImplementedError
    
    def retract(self, x, v):
        """Retract from tangent space back to manifold."""
        raise NotImplementedError
    
class EuclideanManifold(Manifold):
    """Standard Euclidean space (no constraint)."""
    def __init__(self, dim):
        super().__init__(dim)
    
    def random_point(self):
        return np.zeros(self.dim)
    
    def project_to_tangent(self, x, v):
        return v  # No projection needed
    
    def retract(self, x, v):
        return x + v  # Simple addition
    
    def to_euclidean(self, x):
        """Convert manifold point to Euclidean vector for prompt computation."""
        return x  # Already Euclidean


class DirectionMagnitudeManifold(Manifold):
    """Manifold where z = r * u, with u on S^{dim-1} and r > 0.
    
    Parameterization: We store (log_r, u) where:
    - log_r ∈ R (1 dimension) 
    - u ∈ R^dim is a unit vector on S^{dim-1} (dim dimensions, but 1 DoF constrained)
    
    Internal representation: dim+1 dimensional vector [log_r, u_1, u_2, ..., u_dim]
    Output (to_euclidean): dim dimensional vector r * u
    
    This separates the "direction" (on sphere) from "magnitude" (positive real).
    For BBT: This allows the optimizer to separately explore:
    - Which direction in the intrinsic space to move (u on unit sphere)
    - How far to go in that direction (r = exp(log_r) > 0)
    """
    def __init__(self, dim, init_log_r=0.0):
        # Note: internal dimension is dim+1 (log_r + u), but output is dim
        super().__init__(dim + 1)  # Internal dimension for optimizer
        self.output_dim = dim  # Actual output dimension for prompt
        self.init_log_r = init_log_r  # Initial log magnitude
        
    def _to_direction_magnitude(self, z):
        """Convert z to (log_r, u) representation.
        z = [log_r, u_1, u_2, ..., u_dim] where u is on S^{dim-1}."""
        log_r = z[0]
        u = z[1:]  # dim-dimensional unit vector
        return log_r, u
    
    def _to_z(self, log_r, u):
        """Convert (log_r, u) back to internal z vector."""
        return np.concatenate([[log_r], u])
    
    def to_euclidean(self, z):
        """Convert manifold point to Euclidean vector for prompt computation.
        
        Returns: r * u as a dim-dimensional vector (output_dim = dim).
        """
        log_r, u = self._to_direction_magnitude(z)
        r = np.exp(np.clip(log_r, -10, 10))  # Clip to prevent overflow
        # Normalize u to unit vector (should already be, but ensure numerical stability)
        norm_u = np.linalg.norm(u)
        if norm_u > 1e-10:
            u_normalized = u / norm_u
        else:
            u_normalized = np.zeros(self.output_dim)
            u_normalized[0] = 1.0
        return r * u_normalized
    
    def random_point(self):
        """Generate a random point on the manifold."""
        log_r = self.init_log_r
        u = np.random.randn(self.output_dim)
        u = u / np.linalg.norm(u)  # Normalize to unit sphere
        return self._to_z(log_r, u)
    
    def project_to_tangent(self, z, v):
        """Project v to tangent space at z."""
        log_r, u = self._to_direction_magnitude(z)
        v_log_r = v[0]  # No projection needed for log_r (it's in R)
        v_u = v[1:]
        # Project v_u to tangent space of sphere: v - <v,u>u
        v_u_proj = v_u - np.dot(u, v_u) * u
        return self._to_z(v_log_r, v_u_proj)
    
    def retract(self, z, v):
        """Retraction: add for log_r, normalize for u."""
        log_r, u = self._to_direction_magnitude(z)
        v_log_r = v[0]
        v_u = v[1:]
        
        new_log_r = log_r + v_log_r
        new_u = u + v_u
        norm_new_u = np.linalg.norm(new_u)
        if norm_new_u < 1e-10:
            new_u = u  # Keep old direction if perturbation is too small
        else:
            new_u = new_u / norm_new_u
        
        return self._to_z(new_log_r, new_u)
    
class TruncatedRiemannianOnePlusOneES:
    """Truncated Riemannian (1+1)-ES with trust region.
    
    Uses fixed step-size decay σ_k = σ_0 / sqrt(k+1) and truncation mechanism
    to limit exploration within a trust region of radius R.
    """
    def __init__(self, manifold, sigma=1.0, truncation_radius=1.0, seed=None, budget=8000):
        self.manifold = manifold
        self.dim = manifold.dim
        self.sigma0 = sigma  # Initial step size
        self.sigma = sigma
        self.truncation_radius = truncation_radius
        self.budget = budget
        self.num_evals = 0
        self.iteration = 0
        
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize parent on the manifold
        self.parent = manifold.random_point()
        self.parent_fitness = None
        
        # For tracking truncation
        self.num_truncated = 0
        self.offspring = None
        
    def ask(self):
        """Generate one offspring with truncation mechanism."""
        # Update step size: σ_k = σ_0 / sqrt(k+1)
        self.sigma = self.sigma0 / np.sqrt(self.iteration + 1)
        
        # Sample tangent vector
        v_k = np.random.randn(self.dim)
        u_k = self.manifold.project_to_tangent(self.parent, v_k)
        
        # Normalize to get direction
        norm_u = np.linalg.norm(u_k)
        if norm_u > 1e-10:
            u_k = u_k / norm_u
        
        # Scale by step size
        tangent_step = self.sigma * u_k
        
        # Truncation: check if ||σ_k * u_k|| <= R
        step_norm = np.linalg.norm(tangent_step)
        if step_norm <= self.truncation_radius:
            # Accept the step
            self.offspring = self.manifold.retract(self.parent, tangent_step)
            self.truncated = False
        else:
            # Truncate: no trial move
            self.offspring = self.parent.copy()
            self.truncated = True
            self.num_truncated += 1
        
        return [self.offspring]
    
    def tell(self, solutions, fitnesses):
        """Update based on fitness."""
        self.iteration += 1
        
        # Only evaluate and update if not truncated
        if not self.truncated:
            self.num_evals += 1
            offspring_fitness = fitnesses[0]
            
            # Handle NaN fitness (use parent fitness or inf as fallback)
            if not np.isfinite(offspring_fitness):
                if self.parent_fitness is not None and np.isfinite(self.parent_fitness):
                    offspring_fitness = self.parent_fitness
                else:
                    offspring_fitness = float('inf')
            
            # Selection: keep better solution
            if self.parent_fitness is None or offspring_fitness <= self.parent_fitness:
                self.parent = self.offspring.copy()
                self.parent_fitness = offspring_fitness
        # If truncated, parent stays the same (no function evaluation needed)
    
    def stop(self):
        """Stop when budget of evaluations is reached."""
        return self.num_evals >= self.budget
    
    @property
    def result(self):
        return [self.parent, self.parent_fitness]
    
    def get_stats(self):
        """Return statistics about truncation."""
        return {
            'num_evals': self.num_evals,
            'num_iterations': self.iteration,
            'num_truncated': self.num_truncated,
            'truncation_rate': self.num_truncated / max(self.iteration, 1),
        }


random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


class LMForwardAPI:
    def __init__(self, model_name='roberta-large', n_prompt_tokens=50, task_name='sst2',
                 loss_type='hinge', init_prompt_path=None):
        if model_name in ['roberta-base', 'roberta-large']:
            self.config = RobertaConfig.from_pretrained(model_name)
            self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
            self.model = RobertaForMaskedLM.from_pretrained(
                model_name,
                config=self.config,
                n_prompt_tokens=n_prompt_tokens,
                inference_framework=inference_framework,
                onnx_model_path=onnx_model_path,
            )
            self.model.lm_head.bias = torch.nn.parameter.Parameter(torch.zeros(self.config.vocab_size))
        else:
            raise NotImplementedError
        if inference_framework == 'ort':
            self.model.roberta = None
        if cat_or_add == 'cat':
            self.model.set_concat_prompt(True)
            if init_prompt_path is not None:
                print('Initialize prompt embedding from {}'.format(init_prompt_path))
                self.init_prompt = torch.load(init_prompt_path).weight.cpu().reshape(-1)
            else:
                print('Initial prompt embedding not found. Initialize to zero embedding.')
                self.init_prompt = torch.zeros(n_prompt_tokens * self.config.hidden_size)
            print('Shape of initial prompt embedding: {}'.format(self.init_prompt.shape))
        else:
            self.init_prompt = None
        self.model.to(device)
        self.model.eval()
        self.linear = torch.nn.Linear(intrinsic_dim, n_prompt_tokens * self.config.hidden_size, bias=False)
        if random_proj == 'normal':
            # calculate std for normal distribution
            embedding = self.model.roberta.get_input_embeddings().weight.clone().cpu()
            mu_hat = np.mean(embedding.reshape(-1).detach().cpu().numpy())
            std_hat = np.std(embedding.reshape(-1).detach().cpu().numpy())
            mu = 0.0
            std = alpha * std_hat / (np.sqrt(intrinsic_dim) * sigma)
            print('[Embedding] mu: {} | std: {} [RandProj]  mu: {} | std: {}'.format(mu_hat, std_hat, mu, std))
            for p in self.linear.parameters():
                torch.nn.init.normal_(p, mu, std)
        self.best_train_perf = 0.0
        self.best_dev_perf = 0.0
        self.best_prompt = None
        self.num_call = 0
        self.print_every = print_every
        self.eval_every = eval_every
        self.loss_type = loss_type
        if task_name == 'sst2':
            self.metric = SST2Metric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'SST2Metric'
        elif task_name == 'agnews':
            self.metric = AGNewsMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'AGNewsMetric'
        elif task_name == 'yelpp':
            self.metric = YelpPMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'YelpPMetric'
        elif task_name == 'dbpedia':
            self.metric = DBPediaMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'DBPediaMetric'
        elif task_name == 'rte':
            self.metric = RTEMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'RTEMetric'
        elif task_name == 'mrpc':
            self.metric = MRPCMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'f1'
            self.metric_name = 'MRPCMetric'
        elif task_name == 'snli':
            self.metric = SNLIMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'SNLIMetric'
        else:
            raise NotImplementedError
        self.margin = self.metric.margin
        self.ce_loss = torch.nn.CrossEntropyLoss(reduction='mean')

    def calc_metric(self, logits, target):
        label_map = self.metric.label_map

        converted_target = target.clone()
        for key, val in label_map.items():
            converted_target[target == key] = val
        interest_index = list(label_map.keys())
        logits = logits[:, interest_index]
        pred = logits.argmax(dim=-1)

        if self.metric_key == 'acc':
            perf = (pred == converted_target).sum() / len(target)
        elif self.metric_key == 'f1':
            perf = f1_score(converted_target.detach().cpu().numpy().tolist(),
                            pred.detach().cpu().numpy().tolist())
        else:
            raise KeyError(f'[Metric] Only support [acc, f1], got {self.metric_key} instead.')

        if self.loss_type == 'hinge':
            loss = hinge_loss(logits, converted_target, margin=self.margin, reduction='sum').item() / len(target)
        elif self.loss_type == 'ce':
            loss = self.ce_loss(logits, converted_target).item()
        elif self.loss_type == 'perf':
            loss = -1 * perf
        else:
            raise KeyError(f'[Loss] Only support [hinge, ce, perf], got {self.loss_type} instead.')

        return loss, perf

    def eval(self, prompt_embedding=None, test_data=None):
        self.num_call += 1
        if prompt_embedding is None:
            prompt_embedding = self.best_prompt
        if test_data is None:
            bsz = len(dev_data['input_ids'])  # batch size of dev data is the orignal batch size of training data
        else:
            bsz = batch_size  # for test data
        tmp_prompt = copy.deepcopy(prompt_embedding)  # list or numpy.ndarray
        if isinstance(prompt_embedding, list):  # multiple queries
            pe_list = []
            for pe in prompt_embedding:
                z = torch.tensor(pe).type(torch.float32)  # z
                z = self.linear(z)  # Az
                if self.init_prompt is not None:
                    z = z + self.init_prompt  # Az + p_0
                pe_list.append(z.reshape(n_prompt_tokens, -1).repeat(bsz, 1, 1))
            prompt_embedding = torch.cat(pe_list)  # num_workers*bsz x prompt_len x dim
            assert len(prompt_embedding) == len(train_data['input_ids'])
        elif isinstance(prompt_embedding, np.ndarray):  # single query or None
            prompt_embedding = torch.tensor(prompt_embedding).type(torch.float32)  # z
            prompt_embedding = self.linear(prompt_embedding)  # Az
            if self.init_prompt is not None:
                prompt_embedding = prompt_embedding + self.init_prompt  # Az + p_0
            prompt_embedding = prompt_embedding.reshape(n_prompt_tokens, -1).repeat(bsz, 1, 1)
        else:
            raise ValueError(
                f'[Prompt Embedding] Only support [list, numpy.ndarray], got `{type(prompt_embedding)}` instead.'
            )
        self.model.set_prompt_embedding(prompt_embedding)

        if isinstance(test_data, DataSet):
            if prompt_embedding.shape[0] > bsz:
                raise ValueError('Provide a single prompt embedding for testing.')
            test_tester = Tester(data=test_data, model=self.model, metrics=self.metric, batch_size=batch_size,
                                 num_workers=1, device=device, use_tqdm=True)
            results = test_tester.test()
            test_acc = results[self.metric_name][self.metric_key]
            return test_acc
        else:
            for k, v in train_data.items():
                train_data[k] = v.to(device)
            with torch.no_grad():
                logits = self.model(
                    input_ids=train_data['input_ids'],
                    attention_mask=train_data['attention_mask'],
                    mask_pos=train_data['mask_pos'],
                )['logits']

            loss, perf = self.calc_metric(logits, train_data['labels'])


            if perf > self.best_train_perf:
                self.best_train_perf = perf


            if self.num_call % self.print_every == 0:
                print(
                    '[# API Calls {}] loss: {}. Current perf: {}. Best perf so far: {}'.format(
                        self.num_call,
                        round(float(loss), 4),
                        round(float(perf), 4),
                        round(float(self.best_train_perf), 4)))

            if self.num_call % self.eval_every == 0:
                print('********* Evaluated on dev set *********')
                for k, v in dev_data.items():
                    dev_data[k] = v.to(device)
                with torch.no_grad():
                    logits = self.model(
                        input_ids=dev_data['input_ids'],
                        attention_mask=dev_data['attention_mask'],
                        mask_pos=dev_data['mask_pos'],
                    )['logits']

                dev_loss, dev_perf = self.calc_metric(logits, dev_data['labels'])


                if dev_perf > self.best_dev_perf:
                    self.best_dev_perf = dev_perf
                    self.best_prompt = copy.deepcopy(tmp_prompt)
                print('Dev loss: {}. Dev perf: {}. Best dev perf: {}'.format(
                    round(float(dev_loss), 4),
                    round(float(dev_perf), 4),
                    round(float(self.best_dev_perf), 4)))
                print('********* Done *********')
            return loss


if model_name in ['roberta-base', 'roberta-large']:
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
else:
    raise NotImplementedError

cache_fn = f"caches/data_{model_name.replace('/', '-')}_{task_name}_{n_prompt_tokens}_{seed}.pt"
DataLoader = {
    'sst2': SST2Loader,
    'agnews': AGNewsLoader,
    'yelpp': YelpPLoader,
    'dbpedia': DBPediaLoader,
    'rte': RTELoader,
    'mrpc': MRPCLoader,
    'snli': SNLILoader,
}


@cache_results(cache_fn, _refresh=False)
def get_data(task_name, tokenizer):
    if task_name in ['agnews', 'yelpp', 'dbpedia', 'snli']:
        splits = ['train', 'test']
    else:  # for datasets without test set, we use dev set
        splits = ['train', 'validation']
    if args.cat_or_add == 'cat':
        data_bundle = DataLoader[task_name](tokenizer=tokenizer, n_prompt_tokens=0).my_load(splits)
    else:
        data_bundle = DataLoader[task_name](tokenizer=tokenizer, n_prompt_tokens=n_prompt_tokens).my_load(splits)
    return data_bundle


def construct_true_few_shot_data(train_data, k_shot):
    train_label_count = {}
    dev_label_count = {}
    new_train_data = DataSet()
    new_dev_data = DataSet()
    all_indices = [_ for _ in range(len(train_data))]
    np.random.shuffle(all_indices)

    for index in all_indices:
        label = train_data[index]['labels']
        if label < 0:
            continue

        if label not in train_label_count:
            train_label_count[label] = 0
        if label not in dev_label_count:
            dev_label_count[label] = 0

        if train_label_count[label] < k_shot:
            new_train_data.append(train_data[index])
            train_label_count[label] += 1
        elif dev_label_count[label] < k_shot:
            new_dev_data.append(train_data[index])
            dev_label_count[label] += 1

    new_train_data.set_input("input_ids", "attention_mask", "mask_pos")
    new_dev_data.set_input("input_ids", "attention_mask", "mask_pos")

    new_train_data.set_target("labels")
    new_dev_data.set_target("labels")
    return new_train_data, new_dev_data


data_bundle = get_data(task_name=task_name, tokenizer=tokenizer)
if task_name in ['agnews', 'yelpp', 'dbpedia', 'snli']:
    train_data, test_data = data_bundle.get_dataset('train'), data_bundle.get_dataset('test')
else:
    train_data, test_data = data_bundle.get_dataset('train'), data_bundle.get_dataset('validation')

train_data, dev_data = construct_true_few_shot_data(train_data, k_shot)
for ds in [train_data, dev_data, test_data]:
    ds.set_pad_val('input_ids', tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    ds.set_pad_val('attention_mask', 0)
print('# of train data: {}'.format(len(train_data)))
print('Example:')
print(train_data[0])
print('\n# of dev data: {}'.format(len(dev_data)))
print('Example:')
print(dev_data[0])
print('\n# of test data: {}'.format(len(test_data)))
print('Example:')
print(test_data[0])

train_data = {
    'input_ids': torch.tensor(train_data['input_ids'].get(list(range(len(train_data))))),
    'attention_mask': torch.tensor(train_data['attention_mask'].get(list(range(len(train_data))))),
    'mask_pos': torch.tensor(train_data['mask_pos'].get(list(range(len(train_data))))),
    'labels': torch.tensor(train_data['labels'].get(list(range(len(train_data))))),
}
dev_data = {
    'input_ids': torch.tensor(dev_data['input_ids'].get(list(range(len(dev_data))))),
    'attention_mask': torch.tensor(dev_data['attention_mask'].get(list(range(len(dev_data))))),
    'mask_pos': torch.tensor(dev_data['mask_pos'].get(list(range(len(dev_data))))),
    'labels': torch.tensor(dev_data['labels'].get(list(range(len(dev_data))))),
}

model_forward_api = LMForwardAPI(
    model_name=model_name,
    n_prompt_tokens=n_prompt_tokens,
    task_name=task_name,
    loss_type=loss_type,
    init_prompt_path=init_prompt_path
)

# Create manifold
manifold = get_manifold(manifold_type, intrinsic_dim, init_log_r=args.init_log_magnitude)
print('Manifold: {} (dim={})'.format(manifold_type, intrinsic_dim))

# Create optimizer
es = TruncatedRiemannianOnePlusOneES(manifold=manifold, sigma=sigma,
                                     truncation_radius=truncation_radius,
                                     seed=seed, budget=budget)
print('Algorithm: {}'.format(alg))

iteration_count = 0
while not es.stop():
    solutions = es.ask()
    # Convert manifold points to Euclidean vectors for prompt computation
    solutions_euclidean = [manifold.to_euclidean(x) for x in solutions]
    fitnesses = [model_forward_api.eval(x) for x in solutions_euclidean]
    es.tell(solutions, fitnesses)
    
    # Log magnitude for DirectionMagnitudeManifold
    if manifold_type == 'direction_magnitude' and iteration_count % print_every == 0:
        # Get current best solution's magnitude
        best_solution = es.result[0]
        log_r = best_solution[0]
        r = np.exp(np.clip(log_r, -10, 10))
        print(f'  [Manifold] magnitude r = {r:.4f} (log_r = {log_r:.4f})')
    iteration_count += 1


# Print truncation statistics
if alg == 'TruncatedOnePlusOne':
    stats = es.get_stats()
    print('Truncation Statistics:')
    print('  Total iterations: {}'.format(stats['num_iterations']))
    print('  Function evaluations: {}'.format(stats['num_evals']))
    print('  Truncated iterations: {}'.format(stats['num_truncated']))
    print('  Truncation rate: {:.2%}'.format(stats['truncation_rate']))

print('Evaluate on test data...')
test_acc = model_forward_api.eval(test_data=test_data)
print('Test acc: {}'.format(round(test_acc, 4)))
