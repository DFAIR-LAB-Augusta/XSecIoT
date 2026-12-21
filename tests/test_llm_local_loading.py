import torch

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from firce.novelty.llm_reporting import TransformersLocalBackend

_CORPUS = 'novelty detected class benign user assistant summary label'


def _make_tiny_model_and_tokenizer():
    tokenizer = Tokenizer(models.WordLevel(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordLevelTrainer(special_tokens=['[UNK]', '[PAD]', '[BOS]', '[EOS]'])
    tokenizer.train_from_iterator([_CORPUS], trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]', bos_token='[BOS]', eos_token='[EOS]'
    )
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config), tokenizer


def test_from_pretrained_loads_offline_with_pinned_kwargs(monkeypatch, tmp_path):
    model, tokenizer = _make_tiny_model_and_tokenizer()
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')

    seen = {}
    real_model_load = AutoModelForCausalLM.from_pretrained
    real_tok_load = AutoTokenizer.from_pretrained

    def spy_model(path, **kwargs):
        seen['model'] = kwargs
        return real_model_load(path, **kwargs)

    def spy_tok(path, **kwargs):
        seen['tokenizer'] = kwargs
        return real_tok_load(path, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', spy_model)
    monkeypatch.setattr(AutoTokenizer, 'from_pretrained', spy_tok)

    backend = TransformersLocalBackend.from_pretrained(str(tmp_path), device='cpu', revision=None, dtype='float32')

    expected = {'local_files_only': True, 'trust_remote_code': False, 'revision': None, 'dtype': 'float32'}
    assert seen == {'model': expected, 'tokenizer': expected}
    assert backend.model.dtype == torch.float32
    assert isinstance(backend.generate('novelty detected', max_new_tokens=3), str)


def test_generate_applies_chat_template_when_set():
    model, tokenizer = _make_tiny_model_and_tokenizer()
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        '{% if add_generation_prompt %}assistant{% endif %}'
    )
    backend = TransformersLocalBackend(model, tokenizer, device='cpu')
    captured = []
    real_generate = backend.model.generate

    def spy_generate(**kwargs):
        captured.append(kwargs['input_ids'][0].tolist())
        return real_generate(**kwargs)

    backend.model.generate = spy_generate
    backend.generate('novelty detected', max_new_tokens=2)

    expected = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': 'novelty detected'}], add_generation_prompt=True, tokenize=True, return_dict=True
    )['input_ids']
    assert captured == [list(expected)]
    assert captured[0] != tokenizer('novelty detected')['input_ids']


def test_generate_tokenizes_raw_prompt_without_chat_template():
    model, tokenizer = _make_tiny_model_and_tokenizer()
    assert not tokenizer.chat_template
    backend = TransformersLocalBackend(model, tokenizer, device='cpu')
    captured = []
    real_generate = backend.model.generate

    def spy_generate(**kwargs):
        captured.append(kwargs['input_ids'][0].tolist())
        return real_generate(**kwargs)

    backend.model.generate = spy_generate
    backend.generate('novelty detected', max_new_tokens=2)

    assert captured == [tokenizer('novelty detected')['input_ids']]
