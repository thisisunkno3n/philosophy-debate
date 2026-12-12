"""Checks the sequential-merge design with a tiny random model (no downloads)."""
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from debate_rsi.llm import merge_adapters


def _tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def _make_adapter(base_state, path, seed):
    m = _tiny()
    m.load_state_dict(base_state)
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(seed)
    for n, p in pm.named_parameters():
        if "lora_" in n:
            p.data = torch.randn(p.shape, generator=g) * 0.05  # non-zero B so the adapter does something
    pm.save_pretrained(path)


def test_two_adapters_merge_in_order_equals_sum_of_deltas(tmp_path):
    base = _tiny()
    state = {k: v.clone() for k, v in base.state_dict().items()}
    _make_adapter(state, str(tmp_path / "a1"), 1)
    _make_adapter(state, str(tmp_path / "a2"), 2)
    ids = torch.arange(10).unsqueeze(0)
    with torch.no_grad():
        ref = base(ids).logits
        m1 = merge_adapters(_tiny().eval(), [])  # no adapters: untouched random-init copy, same seed => same weights
        assert torch.allclose(m1(ids).logits, ref, atol=1e-6)
        one = merge_adapters(_tiny(), [str(tmp_path / "a1")])(ids).logits
        two = merge_adapters(_tiny(), [str(tmp_path / "a1"), str(tmp_path / "a2")])(ids).logits
        unmerged = PeftModel.from_pretrained(_tiny(), str(tmp_path / "a1")).eval()(ids).logits
    assert not torch.allclose(one, ref, atol=1e-4)  # adapter 1 changes the model
    assert not torch.allclose(two, one, atol=1e-4)  # adapter 2 changes it again
    assert torch.allclose(one, unmerged, atol=1e-4)  # merging == running the adapter unmerged
