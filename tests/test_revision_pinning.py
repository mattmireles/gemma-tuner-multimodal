from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gemma_tuner.models.gemma.family import GemmaFamily


def test_load_base_model_threads_revision_to_autoconfig_and_model_loader(monkeypatch):
    from gemma_tuner.models.gemma import base_model_loader as loader

    seen: dict[str, object] = {}

    def fake_config_from_pretrained(model_id: str, **kwargs):
        seen["config_model_id"] = model_id
        seen["config_kwargs"] = kwargs
        return SimpleNamespace(architectures=["Gemma2ForCausalLM"], model_type="gemma2")

    def fake_causallm_from_pretrained(model_id: str, **kwargs):
        seen["model_model_id"] = model_id
        seen["model_kwargs"] = kwargs
        return object()

    monkeypatch.setattr(loader.AutoConfig, "from_pretrained", staticmethod(fake_config_from_pretrained))
    monkeypatch.setattr(loader.AutoModelForCausalLM, "from_pretrained", staticmethod(fake_causallm_from_pretrained))

    model = loader.load_base_model_for_gemma(
        "google/gemma-3n-E2B-it",
        family=GemmaFamily.GEMMA_3N,
        torch_dtype="float32",
        attn_implementation="eager",
        revision="abc123",
    )

    assert model is not None
    assert seen["config_model_id"] == "google/gemma-3n-E2B-it"
    assert seen["model_model_id"] == "google/gemma-3n-E2B-it"
    assert seen["config_kwargs"] == {"trust_remote_code": True, "revision": "abc123"}
    assert seen["model_kwargs"]["revision"] == "abc123"


def test_export_model_dir_threads_revision_to_processor(monkeypatch, tmp_path):
    from gemma_tuner.scripts import export as export_mod

    model_dir = tmp_path / "gemma-3n-local-model"
    model_dir.mkdir()

    class _FakeModel:
        def save_pretrained(self, out_dir: str) -> None:
            seen["saved_model_dir"] = out_dir

        def parameters(self):
            return []

    class _FakeProcessor:
        def save_pretrained(self, out_dir: str) -> None:
            seen["saved_processor_dir"] = out_dir

    seen: dict[str, object] = {}

    monkeypatch.setattr(export_mod, "get_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(export_mod, "load_base_model_for_gemma", lambda *args, **kwargs: _FakeModel())

    def fake_processor_from_pretrained(source: str, **kwargs):
        seen["processor_source"] = source
        seen["processor_kwargs"] = kwargs
        return _FakeProcessor()

    monkeypatch.setattr(export_mod.AutoProcessor, "from_pretrained", staticmethod(fake_processor_from_pretrained))

    out_dir = export_mod.export_model_dir(str(model_dir), model_revision="abc123")

    assert out_dir.endswith("-export")
    assert seen["processor_source"] == str(model_dir)
    assert seen["processor_kwargs"]["revision"] == "abc123"
    assert seen["saved_model_dir"] == out_dir
    assert seen["saved_processor_dir"] == out_dir


def test_ops_export_forwards_model_revision(monkeypatch):
    from gemma_tuner.core import ops
    from gemma_tuner.scripts import export as export_mod

    seen: dict[str, object] = {}

    def fake_export_model_dir(
        model_path_or_profile: str,
        model_revision: str | None = None,
        base_model: str | None = None,
    ) -> None:
        seen["model_path_or_profile"] = model_path_or_profile
        seen["model_revision"] = model_revision
        seen["base_model"] = base_model

    monkeypatch.setattr(export_mod, "export_model_dir", fake_export_model_dir)

    ops.export("google/gemma-3n-E2B-it", model_revision="abc123", base_model="google/gemma-3n-E2B-it")

    assert seen == {
        "model_path_or_profile": "google/gemma-3n-E2B-it",
        "model_revision": "abc123",
        "base_model": "google/gemma-3n-E2B-it",
    }


def _write_adapter(adapter_dir: Path, declared_base: str) -> None:
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": declared_base}))


def test_export_adapter_refuses_base_model_from_adapter_config(monkeypatch, tmp_path):
    from gemma_tuner.scripts import export as export_mod

    adapter_dir = tmp_path / "adapter-attack"
    _write_adapter(adapter_dir, "attacker/tiny-random-gemma3-base")

    loaded: list[object] = []
    monkeypatch.setattr(export_mod, "get_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(export_mod, "load_base_model_for_gemma", lambda *a, **k: loaded.append((a, k)))

    with pytest.raises(ValueError, match="Refusing to export LoRA adapter"):
        export_mod.export_model_dir(str(adapter_dir))

    assert loaded == []


def test_export_adapter_rejects_base_model_mismatch(monkeypatch, tmp_path):
    from gemma_tuner.scripts import export as export_mod

    adapter_dir = tmp_path / "adapter-mismatch"
    _write_adapter(adapter_dir, "google/gemma-3n-E2B-it")

    monkeypatch.setattr(export_mod, "get_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(
        export_mod,
        "load_base_model_for_gemma",
        lambda *a, **k: pytest.fail("loader must not run on a base-model mismatch"),
    )

    with pytest.raises(ValueError, match="Base model mismatch"):
        export_mod.export_model_dir(str(adapter_dir), base_model="attacker/tiny-random-gemma3-base")


def test_export_adapter_uses_explicit_base_and_records_pinned_revision(monkeypatch, tmp_path):
    import peft

    from gemma_tuner.scripts import export as export_mod

    adapter_dir = tmp_path / "adapter"
    _write_adapter(adapter_dir, "google/gemma-3n-E2B-it")
    seen: dict[str, object] = {}

    class _FakeModel:
        def save_pretrained(self, out_dir: str) -> None:
            seen["saved_model_dir"] = out_dir

        def parameters(self):
            return []

    class _FakePeftModel:
        @classmethod
        def from_pretrained(cls, base: object, adapter: str):
            seen["peft_base"] = base
            seen["adapter"] = adapter
            return cls()

        def merge_and_unload(self):
            return _FakeModel()

    class _FakeProcessor:
        def save_pretrained(self, out_dir: str) -> None:
            seen["saved_processor_dir"] = out_dir

    class _FakeHfApi:
        def model_info(self, model_id: str):
            seen["model_info_id"] = model_id
            return SimpleNamespace(sha="abc123def456")

    def _fake_loader(model_id: str, **kwargs):
        seen["loaded_model_id"] = model_id
        seen["loader_kwargs"] = kwargs
        return object()

    def _fake_processor(source: str, **kwargs):
        seen["processor_source"] = source
        seen["processor_kwargs"] = kwargs
        return _FakeProcessor()

    monkeypatch.setattr(export_mod, "get_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(export_mod, "load_base_model_for_gemma", _fake_loader)
    monkeypatch.setattr(peft, "PeftModel", _FakePeftModel)
    monkeypatch.setattr(export_mod.AutoProcessor, "from_pretrained", staticmethod(_fake_processor))
    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)

    out_dir = export_mod.export_model_dir(
        str(adapter_dir), base_model="google/gemma-3n-E2B-it"
    )

    assert seen["loaded_model_id"] == "google/gemma-3n-E2B-it"
    assert seen["loader_kwargs"]["revision"] == "abc123def456"
    assert seen["model_info_id"] == "google/gemma-3n-E2B-it"
    assert seen["processor_source"] == "google/gemma-3n-E2B-it"
    assert seen["processor_kwargs"]["revision"] == "abc123def456"

    manifest = json.loads((Path(out_dir) / ".integrity.json").read_text())
    assert manifest["metadata"]["base_model"] == "google/gemma-3n-E2B-it"
    assert manifest["metadata"]["base_revision"] == "abc123def456"
    assert manifest["metadata"]["is_lora_adapter"] is True


def test_export_local_full_model_skips_hub_revision_lookup(monkeypatch, tmp_path):
    from gemma_tuner.scripts import export as export_mod

    model_dir = tmp_path / "gemma-3n-local-model"
    model_dir.mkdir()

    class _FakeModel:
        def save_pretrained(self, out_dir: str) -> None:
            pass

        def parameters(self):
            return []

    class _FakeProcessor:
        def save_pretrained(self, out_dir: str) -> None:
            pass

    monkeypatch.setattr(export_mod, "get_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(export_mod, "load_base_model_for_gemma", lambda *a, **k: _FakeModel())
    monkeypatch.setattr(
        export_mod.AutoProcessor,
        "from_pretrained",
        staticmethod(lambda source, **kw: _FakeProcessor()),
    )
    monkeypatch.setattr(
        "huggingface_hub.HfApi",
        lambda: pytest.fail("local export must not contact Hugging Face Hub"),
    )

    out_dir = export_mod.export_model_dir(str(model_dir))

    manifest = json.loads((Path(out_dir) / ".integrity.json").read_text())
    assert manifest["metadata"]["base_model"] == str(model_dir)
    assert manifest["metadata"]["base_revision"] is None
