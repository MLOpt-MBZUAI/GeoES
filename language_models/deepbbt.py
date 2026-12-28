# Adapted from Black-Box-Tuning (https://github.com/txsun1997/Black-Box-Tuning).
# Copyright (c) 2022 Tianxiang Sun, MIT License (full text in bbt.py).

import time
import random

import torch
import argparse
import numpy as np
from fastNLP import cache_results, Tester, DataSet
from transformers import (
    RobertaConfig,
    RobertaTokenizer,
)
from models.deep_modeling_roberta import RobertaForMaskedLM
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
parser.add_argument("--init_log_magnitude", default=1.0, type=float,
                    help='Initial log magnitude (log_r) for DirectionMagnitudeManifold')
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
init_log_magnitude = args.init_log_magnitude
random_proj = args.random_proj
seed = args.seed
loss_type = args.loss_type
print_every = args.print_every
eval_every = args.eval_every
inference_framework = args.inference_framework
onnx_model_path = args.onnx_model_path


random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


def get_manifold(manifold_type, dim, init_log_r=1.0):
    """Factory function to create manifold objects."""
    if manifold_type == 'euclidean':
        return EuclideanManifold(dim)
    elif manifold_type == 'direction_magnitude':
        return DirectionMagnitudeManifold(dim, init_log_r=init_log_r)
    else:
        raise ValueError(f'Unknown manifold type: {manifold_type}')


class Manifold:
    """Base class for manifolds."""
    def __init__(self, dim):
        self.dim = dim

    def random_point(self):
        raise NotImplementedError()

    def project_to_tangent(self, x, v):
        raise NotImplementedError()

    def retract(self, x, v):
        raise NotImplementedError()

    def to_euclidean(self, x):
        raise NotImplementedError()


class EuclideanManifold(Manifold):
    """Standard Euclidean space (no constraint)."""
    def __init__(self, dim):
        super().__init__(dim)

    def random_point(self):
        return np.zeros(self.dim)

    def project_to_tangent(self, x, v):
        return v

    def retract(self, x, v):
        return x + v

    def to_euclidean(self, x):
        return x


class DirectionMagnitudeManifold(Manifold):
    """Manifold where z = r * u, with u on S^{dim-1} and r > 0.

    Internal representation: [log_r, u_1, ..., u_dim] (dim+1)
    """
    def __init__(self, dim, init_log_r=0.0):
        super().__init__(dim + 1)
        self.base_dim = dim
        self.init_log_r = init_log_r

    def _to_direction_magnitude(self, z):
        log_r = z[0]
        u = z[1:]
        # ensure u is unit
        u_norm = np.linalg.norm(u)
        if u_norm < 1e-12:
            u = np.ones_like(u) / np.sqrt(len(u))
        else:
            u = u / u_norm
        return log_r, u

    def _to_z(self, log_r, u):
        return np.concatenate([[log_r], u])

    def to_euclidean(self, z):
        log_r, u = self._to_direction_magnitude(z)
        r = np.exp(log_r)
        return r * u

    def random_point(self):
        u = np.random.randn(self.base_dim)
        u = u / np.linalg.norm(u)
        return self._to_z(self.init_log_r, u)

    def project_to_tangent(self, z, v):
        # z = [log_r, u]
        log_r, u = self._to_direction_magnitude(z)
        # tangent v split
        v_log = v[0]
        v_u = v[1:]
        # project v_u to tangent of sphere at u: v_u - (u^T v_u) u
        v_u_t = v_u - (u.dot(v_u)) * u
        return np.concatenate([[v_log], v_u_t])

    def retract(self, z, v):
        # z = [log_r, u], v = [v_log, v_u_t]
        log_r, u = self._to_direction_magnitude(z)
        v_log = v[0]
        v_u = v[1:]
        new_log_r = log_r + v_log
        # move on sphere using re-normalization (first-order)
        new_u = u + v_u
        new_u_norm = np.linalg.norm(new_u)
        if new_u_norm < 1e-12:
            new_u = u
        else:
            new_u = new_u / new_u_norm
        return self._to_z(new_log_r, new_u)


class TruncatedRiemannianOnePlusOneES:
    """Truncated Riemannian (1+1)-ES with trust region.

    Samples tangent steps and truncates moves whose euclidean step norm
    exceeds `truncation_radius`.
    """
    def __init__(self, manifold, sigma=1.0, truncation_radius=1.0, seed=None, budget=8000):
        self.manifold = manifold
        self.dim = manifold.dim
        self.sigma0 = sigma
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

        # Sample tangent vector in ambient coordinates
        v_k = np.random.randn(self.manifold.dim)
        u_k = self.manifold.project_to_tangent(self.parent, v_k)

        # Normalize direction
        norm_u = np.linalg.norm(u_k)
        if norm_u > 1e-10:
            u_k = u_k / norm_u

        tangent_step = self.sigma * u_k

        # Truncation: convert to euclidean vector and check norm
        eu_step = self.manifold.to_euclidean(self.manifold.retract(self.parent, tangent_step)) - self.manifold.to_euclidean(self.parent)
        step_norm = np.linalg.norm(eu_step)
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

            # Selection: keep better solution (minimize loss)
            if self.parent_fitness is None or offspring_fitness <= self.parent_fitness:
                self.parent = self.offspring.copy()
                self.parent_fitness = offspring_fitness
        # If truncated, parent stays the same (no function evaluation needed)

    def stop(self):
        return self.num_evals >= self.budget

    @property
    def result(self):
        return [self.parent, self.parent_fitness]


class LMForwardAPI:
    def __init__(self, model_name='roberta-large', n_prompt_tokens=50, task_name='sst2',
                 loss_type='hinge'):
        self.model_name = model_name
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

        if random_proj == 'normal':
            self.config.output_hidden_states = True

        if inference_framework == 'ort':
            self.model.roberta = None
        self.best_prefix = torch.zeros(self.config.num_hidden_layers, n_prompt_tokens, self.config.hidden_size,
                                       device=device)
        self.best = None
        self.init_prompt = None
        self.model.to(device)
        self.model.eval()
        self.linear = torch.nn.ModuleList(
            [torch.nn.Linear(intrinsic_dim, n_prompt_tokens * self.config.hidden_size, bias=False) for _ in
             range(self.config.num_hidden_layers)])
        if random_proj == 'normal':
            # calculate std for normal distribution
            embedding = self.model.roberta.get_input_embeddings().weight.clone().cpu()
            mu_hat = np.mean(embedding.reshape(-1).detach().cpu().numpy())
            std_hat = np.std(embedding.reshape(-1).detach().cpu().numpy())
            mu = 0.0
            std = alpha * std_hat / (np.sqrt(intrinsic_dim) * sigma)
            print('[Embedding] mu: {} | std: {} [RandProj]  mu: {} | std: {}'.format(mu_hat, std_hat, mu, std))
            for p in self.linear[0].parameters():
                torch.nn.init.normal_(p, 0.0, std)
            self.intermediate_stats = [(mu, std)]
        self.best_train_perf = 0.0
        self.best_dev_perf = 0.0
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

    def eval(self, prompt_embedding=None, layer_id=None, test_data=None):
        self.num_call += 1
        best_prefix = self.best_prefix.clone()
        if prompt_embedding is not None:
            prompt_embedding = torch.tensor(prompt_embedding).type(torch.float32)  # z
            prompt_embedding = self.linear[layer_id](prompt_embedding).reshape(-1, self.config.hidden_size)  # Az
            best_prefix[layer_id] = prompt_embedding

        self.model.set_prompt_embedding(best_prefix)

        if isinstance(test_data, DataSet):
            self.model.set_prompt_embedding(self.best)
            test_tester = Tester(data=test_data, model=self.model, metrics=self.metric, batch_size=batch_size,
                                 num_workers=1, device=device, use_tqdm=True)
            results = test_tester.test()
            test_acc = results[self.metric_name][self.metric_key]
            return test_acc
        else:
            for k, v in train_data.items():
                train_data[k] = v.to(device)
            with torch.no_grad():
                outputs = self.model(
                    input_ids=train_data['input_ids'],
                    attention_mask=train_data['attention_mask'],
                    mask_pos=train_data['mask_pos'],
                    output_hidden_states=True,
                )
                logits = outputs['logits']
                if random_proj == 'normal' and len(self.intermediate_stats) == 1:
                    # if is the first forward pass, record the range of hidden states of each layer
                    print('Calculating std for random projections...')
                    hidden_states = outputs['hidden_states']
                    for i, h in enumerate(hidden_states[1:-1]):
                        print('[Layer {}]'.format(i + 1))
                        hidden = h.clone().reshape(-1).detach().cpu().numpy()
                        mu_hat = np.mean(hidden)
                        std_hat = np.std(hidden)
                        max_h = np.max(hidden)
                        min_h = np.min(hidden)
                        print(' - Before clipping: mu=%.4f, std=%.4f, min=%.4f, max=%.4f' % (
                            mu_hat, std_hat, min_h, max_h))
                        # Clipping outliers
                        clip_round = 0
                        while clip_round < 5:
                            clip_round += 1
                            min_bound = mu_hat - 3 * std_hat
                            max_bound = mu_hat + 3 * std_hat
                            hidden = np.clip(hidden, min_bound, max_bound)
                            mu_hat = np.mean(hidden)
                            std_hat = np.std(hidden)
                            max_h = np.max(hidden)
                            min_h = np.min(hidden)
                            print(' - After clipping (round %d): mu=%.4f, std=%.4f, min=%.4f, max=%.4f' % (
                                clip_round, mu_hat, std_hat, min_h, max_h))
                        # Calculating std dev for the random projection
                        mu = 0.0
                        std = alpha * std_hat / (np.sqrt(intrinsic_dim) * sigma)
                        print(' - Random Projection: mu=%.4f, std=%.4f' % (mu, std))
                        for p in self.linear[i + 1].parameters():
                            torch.nn.init.normal_(p, mu, std)
                        self.intermediate_stats.append((mu, std))
                    assert len(self.intermediate_stats) == self.config.num_hidden_layers
                    self.model.config.output_hidden_states = None
                    print('Random projections initialized.')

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
                    self.best = best_prefix.clone()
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
)

num_layers = model_forward_api.config.num_hidden_layers

# create ES instances according to selected algorithm
if alg == 'TruncatedOnePlusOne':
    # Create manifold from parsed args
    manifold = get_manifold(manifold_type, intrinsic_dim, init_log_r=init_log_magnitude)
    es_list = [
        TruncatedRiemannianOnePlusOneES(manifold=manifold, sigma=sigma, truncation_radius=truncation_radius, seed=seed, budget=budget // num_layers)
        for _ in range(num_layers)
    ]
    iterations = budget // num_layers
else:
    raise ValueError(f'Unsupported algorithm for deepbbt: {alg}')

start_time = time.time()

for _ in range(iterations):
    for i, es in enumerate(es_list):
        solutions = es.ask()
        # If optimizer uses a manifold internal representation, convert to euclidean vectors for model eval
        if hasattr(es, 'manifold') and es.manifold is not None:
            eu_solutions = [es.manifold.to_euclidean(sol) for sol in solutions]
        else:
            eu_solutions = solutions

        fitnesses = [model_forward_api.eval(x, i) for x in eu_solutions]
        # Tell the ES the (original) solutions and fitnesses
        es.tell(solutions, fitnesses)

        # Update best prefix for this layer depending on optimizer type
        # For TruncatedRiemannianOnePlusOneES, result() returns [parent, fitness]
        res = es.result
        if isinstance(res, list):
            parent = res[0]
            if hasattr(es, 'manifold') and es.manifold is not None:
                best_z = es.manifold.to_euclidean(parent)
            else:
                best_z = parent
        else:
            # fallback
            best_z = None

        if best_z is not None:
            model_forward_api.best_prefix[i] = model_forward_api.linear[i](
                torch.tensor(best_z).type(torch.float32)).reshape(-1, model_forward_api.config.hidden_size)

end_time = time.time()
print('Done. Elapsed time: {} (mins)'.format((end_time - start_time) / 60))
print('Evaluate on test data...')
test_acc = model_forward_api.eval(test_data=test_data)
print('Test acc: {}'.format(round(test_acc, 4)))
