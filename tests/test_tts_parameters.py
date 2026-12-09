"""Engine-independent parameter parsing, identity, and capability contracts."""
import asyncio
from dataclasses import replace
import hashlib
import json

import pytest

from radio_drama.dialogue import ScriptRenderRequest, TtsResource
from radio_drama.document import parse_production_string
from radio_drama.proxy import ProxyTtsConfig, ProxyTtsResource
from radio_drama_tts_container import artifact_name


def test_script_parameters_preserve_values_and_engine_selection():
    root = parse_production_string('''<production tts="default"><speaker-map>A: a.wav</speaker-map>
    <script tts="DeMo: flag value=MiXeD enabled=false empty= expr=a=b">A: Hi.</script>
    <script>A: Again.</script></production>''')
    script, inherited = root.script_nodes
    assert script.tts == "demo"
    assert script.tts_parameters == {"flag": True, "value": "MiXeD", "enabled": "false", "empty": "", "expr": "a=b"}
    assert inherited.tts == "default"
    assert inherited.tts_parameters == {}


def test_script_planning_carries_parameters_to_shared_resource(tmp_path):
    from carthage.dependency_injection import InjectionKey
    from phase1_helpers import make_async_injector
    from radio_drama.config import ProductionConfig

    (tmp_path / "a.wav").write_bytes(b"reference")
    class Capture:
        def __init__(self):
            self.requests = []
        async def register_request(self, request):
            self.requests.append(request)
            return object()

    async def run():
        injector, ainjector = await make_async_injector(ProductionConfig(voice_directory=tmp_path))
        capture = Capture()
        injector.add_provider(InjectionKey(TtsResource, tts="demo"), capture)
        try:
            root = parse_production_string('''<production><speaker-map>A: a.wav</speaker-map>
            <script tts="DEMO: first value=Mixed">A: Hello.</script>
            <script tts="demo: second">A: Again.</script></production>''')
            await root.speaker_map_node.plan(ainjector)
            for script in root.script_nodes:
                await script.plan(ainjector)
            assert [r.parameters for r in capture.requests] == [{"first": True, "value": "Mixed"}, {"second": True}]
        finally:
            injector.close()
    asyncio.run(run())


def test_cache_identity_is_canonical_and_legacy_identity_is_exact():
    legacy = {"dialogue_lines": [], "first_words": "Hello"}
    expected = hashlib.sha256(json.dumps(legacy, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    for options in (None, {}):
        request = ScriptRenderRequest(first_words="Hello", parameters=options)
        assert request.serialize_cache_request() == legacy
        assert request.cache_hash() == expected
    first = ScriptRenderRequest(first_words="Hello", parameters={"z": True, "a": "false"})
    second = ScriptRenderRequest(first_words="Hello", parameters={"a": "false", "z": True})
    assert first.cache_hash() == second.cache_hash()
    assert first.cache_hash() != expected
    assert replace(first, dialogue_contents=[]).parameters == first.parameters
    assert artifact_name(first.serialize_cache_request()) == artifact_name(second.serialize_cache_request())
    assert first.cache_hash() != replace(first, parameters={"z": "true", "a": "false"}).cache_hash()


def test_proxy_capability_gate_preserves_legacy_wire_payload():
    resource = object.__new__(ProxyTtsResource)
    resource.proxy_config = ProxyTtsConfig(name="demo", image="unused")
    resource._capabilities = set()
    assert resource._serialize_request(ScriptRenderRequest()) == {"dialogue_contents": [], "first_words": ""}
    request = ScriptRenderRequest(parameters={"flag": True})
    with pytest.raises(ValueError, match="does not support engine parameters"):
        resource._serialize_request(request)
    resource._capabilities.add("engine_parameters")
    assert resource._serialize_request(request)["parameters"] == {"flag": True}
    assert "parameters" not in resource._serialize_request(ScriptRenderRequest())


def test_nonproxy_resource_rejects_parameters_before_cache_lookup():
    class Resource(TtsResource):
        cache_collection_name = "test"
        async def register_backend_request(self, request):
            raise AssertionError("unsupported request reached backend")
    resource = object.__new__(Resource)
    with pytest.raises(ValueError, match="does not support engine parameters"):
        asyncio.run(resource.register_request(ScriptRenderRequest(parameters={"flag": True})))
