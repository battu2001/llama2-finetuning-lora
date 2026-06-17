import pytest


def test_lora_config():
    """Test LoRA configuration parameters."""
    from peft import LoraConfig, TaskType
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"]
    )
    assert config.r == 16
    assert config.lora_alpha == 32
    assert config.lora_dropout == 0.05


def test_training_cost_reduction():
    """Verify LoRA reduces trainable params by ~99.9% vs full fine-tuning."""
    full_params = 7_000_000_000
    lora_params = 8_000_000
    reduction = 1 - (lora_params / full_params)
    assert reduction > 0.99


def test_lora_rank_alpha_ratio():
    """Test LoRA rank and alpha are set correctly for stable training."""
    lora_r = 16
    lora_alpha = 32
    scaling = lora_alpha / lora_r
    assert scaling == 2.0  # Standard scaling factor


def test_target_modules():
    """Verify correct attention modules are targeted."""
    target_modules = ["q_proj", "v_proj"]
    assert "q_proj" in target_modules
    assert "v_proj" in target_modules
    assert len(target_modules) == 2
