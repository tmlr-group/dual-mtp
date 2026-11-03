"""Main training data, loss coefficients and checkpoint round trips."""
from types import SimpleNamespace
import json
import sys
import copy

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer as FastTokenizer, models
from transformers import (Qwen2Config, Qwen2ForCausalLM,
                          PreTrainedTokenizerFast, TrainingArguments, TrainerCallback,
                          default_data_collator, set_seed)
from peft import LoraConfig, get_peft_model

from dualmtp.data import ParquetDataset
from dualmtp.models.model import DualMTPModel
from dualmtp import train_mtp


def tiny_model(use_lora=False, dropout=0., tie_word_embeddings=False):
    torch.manual_seed(19)
    cfg = Qwen2Config(vocab_size=47, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=32, use_cache=False,
                      tie_word_embeddings=tie_word_embeddings)
    cfg._attn_implementation = 'eager'
    heads = SimpleNamespace(rank=7)
    wrapper = SimpleNamespace(model_name_or_path='offline', head_num=2, head_config=heads)
    backbone = Qwen2ForCausalLM(cfg)
    if use_lora:
        backbone = get_peft_model(backbone, LoraConfig(task_type='CAUSAL_LM', r=2,
            lora_alpha=4, lora_dropout=dropout, target_modules=['q_proj', 'v_proj']))
    return DualMTPModel(backbone, wrapper).float()


def loss_and_grad(tmp_path, coefficient, step=2):
    model = tiny_model()
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[], disable_tqdm=True)
    trainer = train_mtp.MTPTrainer(model=model, args=args, ablation_mode='dual-mtp',
        mask_warmup_lambda=coefficient, ntp_loss_weight=1., mask_loss_weight=.5)
    trainer.state.global_step = step
    trainer.state.max_steps = 20
    inputs = {'input_ids': torch.tensor([[3, 5, 7, 9, 11, 13, 17, 19]]),
              'attention_mask': torch.ones(1, 8, dtype=torch.long)}
    inputs['labels'] = inputs['input_ids'].clone()
    torch.manual_seed(113)
    loss = trainer.compute_loss(model, inputs)
    loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return loss.detach(), grads


def test_fixed_coefficient_changes_loss_and_gradient_before_ramp_finishes(tmp_path):
    ramp = loss_and_grad(tmp_path, None)
    fixed = loss_and_grad(tmp_path, 1.0)
    assert fixed[0] > ramp[0]
    assert not torch.equal(fixed[1], ramp[1])
    ramp_end = loss_and_grad(tmp_path, None, step=1000)
    fixed_end = loss_and_grad(tmp_path, 1.0, step=1000)
    assert torch.equal(ramp_end[0], fixed_end[0])
    assert torch.equal(ramp_end[1], fixed_end[1])


@pytest.mark.parametrize(('checkpoint_format', 'as_directory'), [
    ('safetensors', False), ('safetensors', True), ('pt', False), ('pt', True), ('bin', True)])
def test_evaluator_loads_saved_draft_heads(tmp_path, checkpoint_format, as_directory):
    from dualmtp.eval_math import MathGenerationModel

    model = tiny_model()
    if checkpoint_format == 'safetensors':
        args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
        train_mtp.MTPTrainer(model=model, args=args).save_model(str(tmp_path))
        checkpoint = tmp_path / 'dualmtp_lm_head.safetensors'
    elif checkpoint_format == 'pt':
        checkpoint = tmp_path / 'dualmtp_lm_head.pt'
        torch.save(model.dualmtp_heads.state_dict(), checkpoint)
    else:
        torch.save(model.state_dict(), tmp_path / 'pytorch_model.bin')
        checkpoint = tmp_path
    evaluator = MathGenerationModel.__new__(MathGenerationModel)
    evaluator.base_model = model.base_model
    evaluator.device = 'cpu'
    evaluator.dtype = torch.float32
    evaluator.residual_lmhead = False
    evaluator._load_heads(str(tmp_path if as_directory else checkpoint), {'rank': 7})
    hidden = torch.randn(1, 3, 16)
    for index, head in enumerate(evaluator.dualmtp_heads, start=1):
        torch.testing.assert_close(evaluator._head_logits(head, hidden),
                                   model.apply_head(hidden, index), rtol=0, atol=0)


def test_full_backbone_checkpoint_loads_for_evaluation(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from dualmtp.eval_math import MathGenerationModel

    vocabulary = {'<pad>': 0, '<eos>': 1, '<unk>': 2, **{f't{i}': i for i in range(3, 47)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token='<unk>')),
        pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
    model = tiny_model().eval()
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    trainer = train_mtp.MTPTrainer(model=model, args=args, processing_class=tokenizer)
    trainer.save_model(str(tmp_path))
    assert not (tmp_path/'lora_adapter').exists()
    evaluated = MathGenerationModel(str(tmp_path/'backbone'),
        head_path=str(tmp_path/'dualmtp_lm_head.safetensors'), head_config={'rank': 7},
        device='cpu', dtype=torch.float32, attention_backend='eager')
    tokens = torch.tensor([[3, 5, 7, 9]])
    torch.testing.assert_close(evaluated.base_model(tokens).logits,
                               model.base_model(tokens).logits, rtol=0, atol=0)
    for name, value in evaluated.dualmtp_heads.state_dict().items():
        torch.testing.assert_close(value, model.dualmtp_heads.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize('rows', [[], [{'wrong_column': 'wrong text'}]])
def test_unknown_training_schema_is_rejected(tmp_path, rows):
    path = tmp_path/'bad.parquet'
    pd.DataFrame(rows, columns=['wrong_column']).to_parquet(path)
    with pytest.raises(ValueError, match='Unsupported training columns'):
        ParquetDataset(path, None, 8)


@pytest.mark.parametrize('fields', [('problem', 'solution'), ('question', 'answer'), ('text',)])
def test_supported_rows_preserve_text_and_padding_labels(tmp_path, fields):
    row = {key: value for key, value in zip(fields, ['question', 'answer'])}
    path = tmp_path/'data.parquet'
    pd.DataFrame([row]).to_parquet(path)

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize):
            assert not tokenize
            assert messages == [{'role': 'user', 'content': 'question'},
                                {'role': 'assistant', 'content': 'answer'}]
            return 'question answer'

        def __call__(self, text, **kwargs):
            assert text == ('question' if fields == ('text',) else 'question answer')
            assert kwargs == dict(truncation=True, max_length=8, padding='max_length', return_tensors='pt')
            return {'input_ids': torch.tensor([[1, 2, 0]]), 'attention_mask': torch.tensor([[1, 1, 0]])}

    item = ParquetDataset(path, Tokenizer(), 8)[0]
    assert item['input_ids'].tolist() == [1, 2, 0]
    assert item['labels'].tolist() == [1, 2, -100]


@pytest.mark.parametrize('use_lora', [False, True])
def test_entry_point_initializes_heads_and_preserves_settings(tmp_path, monkeypatch, use_lora):
    base = tiny_model().base_model
    cfg = {'model_name_or_path': 'offline', 'data_path': 'unused.parquet', 'head_num': 2,
           'head_config': dict(rank=7),
           'init_heads_from_lmhead': True,
           'lora_config': dict(enabled=use_lora, rank=2, target_modules=['q_proj', 'v_proj']),
           'mask_warmup_lambda': 1.0,
           'training_args': {'output_dir': str(tmp_path/'output'), 'seed': 123,
                             'gradient_checkpointing': True, 'gradient_accumulation_reduction': 'sum'}}
    path = tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    captured = {}

    class CaptureTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.gradient_accumulation_reduction = kwargs['gradient_accumulation_reduction']
            self.cpr_enabled = False
            self.cpr_fallback_reason = 'gradient checkpointing'

        def train(self, **kwargs):
            pass

        def save_model(self, output_dir):
            pass

    class Tokenizer:
        pad_token = 'pad'
        eos_token = 'eos'

        def __len__(self):
            return 47

    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
    monkeypatch.setattr(train_mtp.AutoTokenizer, 'from_pretrained', lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(train_mtp.AutoConfig, 'from_pretrained', lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(train_mtp.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: base)
    monkeypatch.setattr(train_mtp, 'ParquetDataset', lambda *a: [])
    monkeypatch.setattr(train_mtp, 'DataCollatorForLanguageModeling', lambda **kw: None)
    monkeypatch.setattr(train_mtp.transformers, 'TrainingArguments', lambda **kw: SimpleNamespace(**kw))
    with monkeypatch.context() as patch:
        patch.setattr(train_mtp, 'MTPTrainer', CaptureTrainer)
        train_mtp.main()
    assert captured['mask_warmup_lambda'] == 1.0
    assert captured['args'].seed == 42
    assert captured['args'].gradient_checkpointing is True
    assert captured['gradient_accumulation_reduction'] == 'sum'
    assert captured['args'].bf16 is True
    assert base.is_gradient_checkpointing
    if use_lora:
        assert base.get_input_embeddings()(torch.tensor([[3, 5]])).requires_grad
    u, s, vh = torch.linalg.svd(base.get_output_embeddings().weight.detach(), full_matrices=False)
    expected = (u[:, :7] * s[:7]) @ vh[:7]
    for head in captured['model'].dualmtp_heads:
        torch.testing.assert_close(head.head[1].weight @ head.head[0].weight, expected)
    metadata = json.loads((tmp_path/'output/training_config.json').read_text())
    assert metadata['causal_prefix_reuse']['enabled'] is False
    assert metadata['causal_prefix_reuse']['fallback_reason'] == 'gradient checkpointing'


@pytest.mark.parametrize(('head_num', 'svd_init'), [(0, False), (2, False), (2, True)])
def test_entry_point_reproducible_initialization(tmp_path, monkeypatch, head_num, svd_init):
    snapshot = tmp_path/'model'
    tiny_model().base_model.save_pretrained(snapshot)
    vocabulary = {'[UNK]': 0, '[EOS]': 1, **{f't{i}': i for i in range(2, 47)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=FastTokenizer(models.WordLevel(vocabulary, unk_token='[UNK]')),
        unk_token='[UNK]', eos_token='[EOS]')
    # No pad token: exercise the embedding-resize initialization as well.
    tokenizer.save_pretrained(snapshot)
    cfg = {'model_name_or_path': str(snapshot), 'data_path': 'unused.parquet',
           'head_num': head_num, 'head_config': {'rank': 7},
           'init_heads_from_lmhead': svd_init,
           'lora_config': {'enabled': True, 'rank': 2, 'target_modules': ['q_proj', 'v_proj']},
           'training_args': {'output_dir': str(tmp_path/'output')}}
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps(cfg))
    states = []

    class InitializationCaptured(Exception):
        pass

    class CaptureTrainer:
        def __init__(self, model, args, **kwargs):
            assert args.seed == 42
            assert model.get_input_embeddings().weight.shape[0] == 48
            states.append({name: value.detach().clone() for name, value in model.state_dict().items()})
            raise InitializationCaptured()

    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(config_path)])
    monkeypatch.setattr(train_mtp, 'get_device_map', lambda *a: 'cpu')
    monkeypatch.setattr(train_mtp, 'ParquetDataset', lambda *a: [])
    monkeypatch.setattr(train_mtp.transformers, 'TrainingArguments', lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(train_mtp, 'Trainer', CaptureTrainer)
    monkeypatch.setattr(train_mtp, 'MTPTrainer', CaptureTrainer)
    for incoming_seed in (100, 200):
        set_seed(incoming_seed)
        with pytest.raises(InitializationCaptured):
            train_mtp.main()

    assert any('lora_A' in name and torch.count_nonzero(value) for name, value in states[0].items())
    assert states[0].keys() == states[1].keys()
    for name in states[0]:
        assert torch.equal(states[0][name], states[1][name]), name


@pytest.mark.parametrize('accumulation', [4, 8])
@pytest.mark.parametrize('reduction', ['mean', 'sum'])
def test_training_step_gradient_accumulation(tmp_path, accumulation, reduction):
    reference = tiny_model()
    model = copy.deepcopy(reference)
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[],
        gradient_accumulation_steps=accumulation)
    kwargs = dict(args=args, ablation_mode='full-only', ntp_loss_weight=1.)
    baseline = train_mtp.MTPTrainer(model=reference, **kwargs)
    trainer = train_mtp.MTPTrainer(model=model, gradient_accumulation_reduction=reduction, **kwargs)
    batch = dict(input_ids=torch.tensor([[3, 5, 7, 9, 11, 13]]),
                 attention_mask=torch.ones(1, 6, dtype=torch.long))
    batch['labels'] = batch['input_ids'].clone()
    loss = baseline.compute_loss(reference, batch)
    loss.backward()
    trainer.current_gradient_accumulation_steps = accumulation
    step_loss = trainer.training_step(model, batch, num_items_in_batch=torch.tensor(6*accumulation))
    divisor = accumulation if reduction == 'mean' else 1
    torch.testing.assert_close(step_loss, loss.detach()/divisor)
    for name, param in model.named_parameters():
        expected = dict(reference.named_parameters())[name].grad
        if expected is not None:
            torch.testing.assert_close(param.grad, expected/divisor)


@pytest.mark.parametrize(('use_lora', 'cpr', 'tied', 'sharded'), [
    (True, True, False, False), (True, False, False, False),
    (False, False, False, False), (False, False, True, False),
    (False, False, True, True)])
def test_trainer_resume_matches_uninterrupted_training(tmp_path, use_lora, cpr, tied, sharded):
    rows = []
    for i in range(6):
        tokens = torch.tensor([3+i, 5, 7, 9+i, 11, 13, 17, 19])
        rows.append(dict(input_ids=tokens, labels=tokens.clone(), attention_mask=torch.ones_like(tokens)))

    class StopAfterOneStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 1:
                control.should_training_stop = True

    def make(directory, callbacks=None):
        model = tiny_model(use_lora=use_lora, dropout=.1, tie_word_embeddings=tied)
        if sharded:
            save_backbone = model.base_model.save_pretrained
            model.base_model.save_pretrained = lambda directory: save_backbone(
                directory, max_shard_size='1KB')
        args = TrainingArguments(output_dir=str(directory), use_cpu=True, report_to=[],
            disable_tqdm=True, max_steps=3, per_device_train_batch_size=1,
            gradient_accumulation_steps=2, save_steps=1, logging_strategy='no',
            dataloader_pin_memory=False, remove_unused_columns=False, save_safetensors=False)
        return train_mtp.MTPTrainer(model=model, args=args, train_dataset=rows,
            data_collator=default_data_collator, callbacks=callbacks,
            causal_prefix_reuse_enabled=cpr, ntp_loss_weight=1., mask_warmup_lambda=1.)

    continuous = make(tmp_path/'continuous')
    continuous.train()
    interrupted = make(tmp_path/'resumed', [StopAfterOneStep()])
    interrupted.train()
    checkpoint = tmp_path/'resumed/checkpoint-1'
    assert (checkpoint/'optimizer.pt').is_file()
    assert (checkpoint/'rng_state.pth').is_file()
    if sharded:
        assert (checkpoint/'backbone/model.safetensors.index.json').is_file()
    resumed = make(tmp_path/'resumed')
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == continuous.state.global_step == 3
    for name, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value, continuous.model.state_dict()[name], rtol=0, atol=0)
    for pid, state in resumed.optimizer.state_dict()['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(value, continuous.optimizer.state_dict()['state'][pid][name], rtol=0, atol=0)
    assert resumed.lr_scheduler.state_dict() == continuous.lr_scheduler.state_dict()


@pytest.mark.parametrize('sharded', [False, True])
@pytest.mark.parametrize('damage', ['unrelated_missing', 'both_tied_missing', 'unexpected'])
def test_tied_checkpoint_rejects_other_key_mismatches(tmp_path, sharded, damage):
    from safetensors.torch import load_file, save_file

    model = tiny_model(tie_word_embeddings=True)
    trainer = train_mtp.MTPTrainer(model=model, args=TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, report_to=[]))
    if sharded:
        original_save = model.base_model.save_pretrained
        model.base_model.save_pretrained = lambda directory: original_save(
            directory, max_shard_size='1KB')
    trainer.save_model()
    backbone = tmp_path / 'backbone'
    index_path = backbone / 'model.safetensors.index.json'
    if sharded:
        index = json.loads(index_path.read_text())
        weights = index['weight_map']
        key = ('model.embed_tokens.weight' if damage == 'both_tied_missing'
               else 'model.layers.0.self_attn.q_proj.weight')
        shard = backbone / weights[key]
    else:
        shard = backbone / 'model.safetensors'
    state = {name: tensor.clone() for name, tensor in load_file(str(shard)).items()}
    if damage == 'unexpected':
        state['unknown.weight'] = torch.zeros(1)
        if sharded:
            weights['unknown.weight'] = shard.name
    else:
        key = ('model.embed_tokens.weight' if damage == 'both_tied_missing'
               else 'model.layers.0.self_attn.q_proj.weight')
        del state[key]
        if sharded:
            del weights[key]
    save_file(state, str(shard), metadata={'format': 'pt'})
    if sharded:
        index_path.write_text(json.dumps(index))
    with pytest.raises(RuntimeError, match='Invalid backbone checkpoint'):
        trainer._load_from_checkpoint(str(tmp_path))


@pytest.mark.parametrize('safe_serialization', [False, True])
@pytest.mark.parametrize('damage', ['missing', 'unexpected'])
def test_sharded_checkpoint_rejects_tensor_keys_that_disagree_with_index(
        tmp_path, safe_serialization, damage):
    from safetensors.torch import load_file, save_file

    model = tiny_model(tie_word_embeddings=True)
    trainer = train_mtp.MTPTrainer(model=model, args=TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, report_to=[]))
    original_save = model.base_model.save_pretrained
    model.base_model.save_pretrained = lambda directory: original_save(
        directory, max_shard_size='1KB', safe_serialization=safe_serialization)
    trainer.save_model()
    backbone = tmp_path / 'backbone'
    index_path = backbone / ('model.safetensors.index.json' if safe_serialization
                             else 'pytorch_model.bin.index.json')
    original_index = index_path.read_bytes()
    key = 'model.layers.0.self_attn.q_proj.weight'
    shard = backbone / json.loads(original_index)['weight_map'][key]
    state = ({name: tensor.clone() for name, tensor in load_file(str(shard)).items()}
             if safe_serialization
             else torch.load(shard, map_location='cpu', weights_only=True))
    if damage == 'missing':
        del state[key]
    else:
        state['unexpected.weight'] = torch.zeros(1)
    if safe_serialization:
        save_file(state, str(shard), metadata={'format': 'pt'})
    else:
        torch.save(state, shard)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with pytest.raises(RuntimeError, match=f'does not match its index:.*{damage} keys'):
        trainer._load_from_checkpoint(str(tmp_path))
    assert index_path.read_bytes() == original_index
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


@pytest.mark.parametrize('pretrained', [False, True])
def test_heads_only_keeps_backbone_frozen_after_optimizer_step(tmp_path, monkeypatch, pretrained):
    base = tiny_model().base_model
    config = {
        'model_name_or_path': 'offline', 'data_path': 'unused.parquet',
        'head_num': 2, 'heads_only': True,
        'head_config': dict(rank=7),
        'lora_config': dict(enabled=True, rank=2, target_modules=['q_proj', 'v_proj']),
        'training_args': {'output_dir': str(tmp_path / 'output')},
    }
    if pretrained:
        adapter = get_peft_model(copy.deepcopy(base), LoraConfig(
            task_type='CAUSAL_LM', r=2, target_modules=['q_proj', 'v_proj']))
        adapter.save_pretrained(tmp_path / 'adapter')
        config['pretrained_lora_path'] = str(tmp_path / 'adapter')
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    captured = {}

    class CaptureTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.gradient_accumulation_reduction = kwargs['gradient_accumulation_reduction']
            self.cpr_enabled = False
            self.cpr_fallback_reason = None

        def train(self, **kwargs):
            pass

        def save_model(self, output_dir):
            pass

    class Tokenizer:
        pad_token = 'pad'
        eos_token = 'eos'

        def __len__(self):
            return 47

    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(config_path)])
    monkeypatch.setattr(train_mtp.AutoTokenizer, 'from_pretrained', lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(train_mtp.AutoConfig, 'from_pretrained', lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(train_mtp.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: base)
    monkeypatch.setattr(train_mtp, 'ParquetDataset', lambda *a: [])
    monkeypatch.setattr(train_mtp, 'DataCollatorForLanguageModeling', lambda **kw: None)
    monkeypatch.setattr(train_mtp.transformers, 'TrainingArguments', lambda **kw: SimpleNamespace(**kw))
    with monkeypatch.context() as patch:
        patch.setattr(train_mtp, 'MTPTrainer', CaptureTrainer)
        train_mtp.main()

    model = captured['model']
    assert all(not p.requires_grad for p in model.base_model.parameters())
    before_backbone = {k: v.clone() for k, v in model.base_model.state_dict().items()}
    before_heads = {k: v.clone() for k, v in model.dualmtp_heads.state_dict().items()}
    trainer = train_mtp.MTPTrainer(model=model, args=TrainingArguments(
        output_dir=str(tmp_path / 'step'), use_cpu=True, report_to=[]),
        ablation_mode='full-only', ntp_loss_weight=captured['ntp_loss_weight'])
    batch = dict(input_ids=torch.tensor([[3, 5, 7, 9, 11, 13]]),
                 attention_mask=torch.ones(1, 6, dtype=torch.long))
    batch['labels'] = batch['input_ids'].clone()
    optimizer = trainer.create_optimizer()
    trainer.compute_loss(model, batch).backward()
    optimizer.step()
    for name, value in model.base_model.state_dict().items():
        torch.testing.assert_close(value, before_backbone[name], rtol=0, atol=0)
    assert any(not torch.equal(value, before_heads[name])
               for name, value in model.dualmtp_heads.state_dict().items())
