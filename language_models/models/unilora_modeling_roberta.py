# coding=utf-8
"""
RoBERTa model with Uni-LoRA for Black-Box Optimization.

This model applies Uni-LoRA modules to specified target modules (query, value by default)
and supports black-box optimization of the low-dimensional theta_d vectors.
"""

import math
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from typing import Tuple, List, Dict
import numpy as np

from transformers.activations import ACT2FN, gelu
from transformers.modeling_outputs import (
    BaseModelOutputWithCrossAttentions,
    BaseModelOutputWithPoolingAndCrossAttentions,
    MaskedLMOutput,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.models.roberta.configuration_roberta import RobertaConfig

from .unilora_module import UniLoRAModule, UniLoRAConfig, compute_norm_factors_for_module


class UniLoRARobertaSelfAttention(nn.Module):
    """RoBERTa Self Attention with Uni-LoRA on query and value."""
    
    def __init__(self, config, layer_idx: int, lora_config: UniLoRAConfig):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, "embedding_size"):
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention "
                f"heads ({config.num_attention_heads})"
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.layer_idx = layer_idx
        self.lora_config = lora_config

        # Original linear layers
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.position_embedding_type = getattr(config, "position_embedding_type", "absolute")
        
        # Create Uni-LoRA modules for target modules
        self.lora_modules = nn.ModuleDict()
        self.lora_module_list = []  # For easy iteration
        
        module_idx = 0
        for target in lora_config.target_modules:
            if target in ['query', 'value', 'key']:
                seed = lora_config.base_seed + layer_idx * 100 + module_idx
                lora_module = UniLoRAModule(
                    in_dim=config.hidden_size,
                    out_dim=self.all_head_size,
                    r=lora_config.r,
                    intrinsic_dim=lora_config.intrinsic_dim,
                    seed=seed,
                )
                lora_module.scaling = lora_config.scaling
                self.lora_modules[target] = lora_module
                self.lora_module_list.append((target, lora_module))
                module_idx += 1
                
    def get_lora_modules(self) -> List[Tuple[str, UniLoRAModule]]:
        """Get all LoRA modules in this layer."""
        return self.lora_module_list

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=False,
    ):
        # Query with LoRA
        mixed_query_layer = self.query(hidden_states)
        if 'query' in self.lora_modules:
            mixed_query_layer = self.lora_modules['query'](hidden_states, mixed_query_layer)

        if encoder_hidden_states is not None:
            mixed_key_layer = self.key(encoder_hidden_states)
            mixed_value_layer = self.value(encoder_hidden_states)
            if 'key' in self.lora_modules:
                mixed_key_layer = self.lora_modules['key'](encoder_hidden_states, mixed_key_layer)
            if 'value' in self.lora_modules:
                mixed_value_layer = self.lora_modules['value'](encoder_hidden_states, mixed_value_layer)
            attention_mask = encoder_attention_mask
        else:
            mixed_key_layer = self.key(hidden_states)
            mixed_value_layer = self.value(hidden_states)
            if 'key' in self.lora_modules:
                mixed_key_layer = self.lora_modules['key'](hidden_states, mixed_key_layer)
            if 'value' in self.lora_modules:
                mixed_value_layer = self.lora_modules['value'](hidden_states, mixed_value_layer)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        return outputs


class UniLoRARobertaSelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class UniLoRARobertaAttention(nn.Module):
    def __init__(self, config, layer_idx: int, lora_config: UniLoRAConfig):
        super().__init__()
        self.self = UniLoRARobertaSelfAttention(config, layer_idx, lora_config)
        self.output = UniLoRARobertaSelfOutput(config)

    def get_lora_modules(self) -> List[Tuple[str, UniLoRAModule]]:
        return self.self.get_lora_modules()

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=False,
    ):
        self_outputs = self.self(
            hidden_states,
            attention_mask,
            head_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            output_attentions,
        )
        attention_output = self.output(self_outputs[0], hidden_states)
        outputs = (attention_output,) + self_outputs[1:]
        return outputs


class UniLoRARobertaIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class UniLoRARobertaOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class UniLoRARobertaLayer(nn.Module):
    def __init__(self, config, layer_idx: int, lora_config: UniLoRAConfig):
        super().__init__()
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = UniLoRARobertaAttention(config, layer_idx, lora_config)
        self.is_decoder = config.is_decoder
        self.add_cross_attention = config.add_cross_attention
        if self.add_cross_attention:
            self.crossattention = UniLoRARobertaAttention(config, layer_idx, lora_config)
        self.intermediate = UniLoRARobertaIntermediate(config)
        self.output = UniLoRARobertaOutput(config)
        self.layer_idx = layer_idx

    def get_lora_modules(self) -> List[Tuple[str, UniLoRAModule]]:
        modules = self.attention.get_lora_modules()
        if self.add_cross_attention:
            modules.extend(self.crossattention.get_lora_modules())
        return modules

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=False,
    ):
        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
        )
        attention_output = self_attention_outputs[0]
        outputs = self_attention_outputs[1:]

        if self.is_decoder and encoder_hidden_states is not None:
            cross_attention_outputs = self.crossattention(
                attention_output,
                attention_mask,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                output_attentions,
            )
            attention_output = cross_attention_outputs[0]
            outputs = outputs + cross_attention_outputs[1:]

        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        outputs = (layer_output,) + outputs
        return outputs


class UniLoRARobertaEncoder(nn.Module):
    def __init__(self, config, lora_config: UniLoRAConfig):
        super().__init__()
        self.config = config
        self.lora_config = lora_config
        self.layer = nn.ModuleList([
            UniLoRARobertaLayer(config, i, lora_config) 
            for i in range(config.num_hidden_layers)
        ])

    def get_all_lora_modules(self) -> List[Tuple[int, str, UniLoRAModule]]:
        """Get all LoRA modules across all layers."""
        modules = []
        for layer_idx, layer in enumerate(self.layer):
            for name, module in layer.get_lora_modules():
                modules.append((layer_idx, name, module))
        return modules

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    ):
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        all_cross_attentions = () if output_attentions and self.config.add_cross_attention else None

        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_head_mask = head_mask[i] if head_mask is not None else None
            
            layer_outputs = layer_module(
                hidden_states,
                attention_mask,
                layer_head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                output_attentions,
            )
            hidden_states = layer_outputs[0]
            
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)
                if self.config.add_cross_attention:
                    all_cross_attentions = all_cross_attentions + (layer_outputs[2],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v for v in [hidden_states, all_hidden_states, all_self_attentions, all_cross_attentions]
                if v is not None
            )
        return BaseModelOutputWithCrossAttentions(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
            cross_attentions=all_cross_attentions,
        )


class UniLoRARobertaEmbeddings(nn.Module):
    """Same as RobertaEmbeddings."""
    
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))
        self.position_embedding_type = getattr(config, "position_embedding_type", "absolute")
        self.padding_idx = config.pad_token_id
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size, padding_idx=self.padding_idx
        )

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None):
        if position_ids is None:
            if input_ids is not None:
                position_ids = self.create_position_ids_from_input_ids(input_ids, self.padding_idx)
            else:
                position_ids = self.create_position_ids_from_inputs_embeds(inputs_embeds)

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
            
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings
        
        if self.position_embedding_type == "absolute":
            position_embeddings = self.position_embeddings(position_ids)
            embeddings += position_embeddings
            
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

    def create_position_ids_from_input_ids(self, input_ids, padding_idx):
        mask = input_ids.ne(padding_idx).int()
        incremental_indices = (torch.cumsum(mask, dim=1).type_as(mask)) * mask
        return incremental_indices.long() + padding_idx

    def create_position_ids_from_inputs_embeds(self, inputs_embeds):
        input_shape = inputs_embeds.size()[:-1]
        sequence_length = input_shape[1]
        position_ids = torch.arange(
            self.padding_idx + 1, sequence_length + self.padding_idx + 1,
            dtype=torch.long, device=inputs_embeds.device
        )
        return position_ids.unsqueeze(0).expand(input_shape)


class UniLoRARobertaPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states):
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class UniLoRARobertaPreTrainedModel(PreTrainedModel):
    config_class = RobertaConfig
    base_model_prefix = "roberta"

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class UniLoRARobertaModel(UniLoRARobertaPreTrainedModel):
    def __init__(self, config, lora_config: UniLoRAConfig = None):
        super().__init__(config)
        self.config = config
        # Use default lora_config if not provided
        if lora_config is None:
            lora_config = UniLoRAConfig()
        self.lora_config = lora_config
        
        self.embeddings = UniLoRARobertaEmbeddings(config)
        self.encoder = UniLoRARobertaEncoder(config, lora_config)
        self.pooler = UniLoRARobertaPooler(config)
        
        self.init_weights()

    def get_all_lora_modules(self):
        return self.encoder.get_all_lora_modules()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        device = input_ids.device if input_ids is not None else inputs_embeds.device

        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=device)
        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)

        if self.config.is_decoder and encoder_hidden_states is not None:
            encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)
        else:
            encoder_extended_attention_mask = None

        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )
        
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output)

        if not return_dict:
            return (sequence_output, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
            cross_attentions=encoder_outputs.cross_attentions,
        )


class UniLoRARobertaLMHead(nn.Module):
    """RoBERTa Head for masked language modeling."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.decoder.bias = self.bias

    def forward(self, features, **kwargs):
        x = self.dense(features)
        x = gelu(x)
        x = self.layer_norm(x)
        x = self.decoder(x)
        return x


class UniLoRARobertaForMaskedLM(UniLoRARobertaPreTrainedModel):
    """RoBERTa with Uni-LoRA for Masked Language Modeling."""
    
    def __init__(self, config, lora_config: UniLoRAConfig = None):
        super().__init__(config)
        self.config = config
        # Use default lora_config if not provided (for from_pretrained compatibility)
        if lora_config is None:
            lora_config = UniLoRAConfig()
        self.lora_config = lora_config
        
        self.roberta = UniLoRARobertaModel(config, lora_config)
        self.lm_head = UniLoRARobertaLMHead(config)
        
        self.init_weights()
        
        # Freeze all parameters except LoRA
        self._freeze_base_model()
        
        # Initialize norm factors for all LoRA modules
        self._init_lora_norm_factors()
        
    def _freeze_base_model(self):
        """Freeze all parameters except LoRA modules."""
        for name, param in self.named_parameters():
            # LoRA parameters are in theta_d, but they are buffers, not parameters
            # So we freeze everything
            param.requires_grad = False
            
    def _init_lora_norm_factors(self):
        """Initialize normalization factors for all LoRA modules."""
        all_modules = self.get_all_lora_modules()
        for layer_idx, name, module in all_modules:
            norm_factor_A, norm_factor_B = compute_norm_factors_for_module(module)
            module.update_norm_factors(norm_factor_A, norm_factor_B)

    def get_all_lora_modules(self) -> List[Tuple[int, str, UniLoRAModule]]:
        """Get all LoRA modules."""
        return self.roberta.get_all_lora_modules()
    
    def get_lora_modules_by_layer(self, layer_idx: int) -> List[Tuple[str, UniLoRAModule]]:
        """Get LoRA modules for a specific layer."""
        all_modules = self.get_all_lora_modules()
        return [(name, module) for l_idx, name, module in all_modules if l_idx == layer_idx]
    
    def set_theta_d_for_module(self, layer_idx: int, module_name: str, theta_d: np.ndarray):
        """Set theta_d for a specific LoRA module."""
        modules = self.get_lora_modules_by_layer(layer_idx)
        for name, module in modules:
            if name == module_name:
                module.set_theta_d(theta_d)
                return
        raise ValueError(f"Module {module_name} not found in layer {layer_idx}")
    
    def set_all_theta_d(self, theta_d_dict: Dict[Tuple[int, str], np.ndarray]):
        """Set theta_d for all modules from a dictionary."""
        for (layer_idx, module_name), theta_d in theta_d_dict.items():
            self.set_theta_d_for_module(layer_idx, module_name, theta_d)

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, new_embeddings):
        self.lm_head.decoder = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        mask_pos=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = outputs[0]
        
        # Get logits at mask positions
        if mask_pos is not None:
            sequence_output = sequence_output[torch.arange(sequence_output.size(0)), mask_pos]
            
        prediction_scores = self.lm_head(sequence_output)

        masked_lm_loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            masked_lm_loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output

        return MaskedLMOutput(
            loss=masked_lm_loss,
            logits=prediction_scores,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
