"""Named TTS engines from the application's XDG configuration."""

import os
import tomllib
from pathlib import Path

from .dialogue import TtsResource
from .openai_tts import OpenAITtsConfig, OpenAITtsResource
from .proxy import ProxyMount, ProxyTtsConfig, configured_proxy_resource


def load_tts_configs(path: Path | None = None) -> dict[str, ProxyTtsConfig | OpenAITtsConfig]:
    if path is None:
        config_home = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
        path = config_home / "radio-drama" / "tts.toml"
    if not path.exists():
        return {}
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    configs: dict[str, ProxyTtsConfig | OpenAITtsConfig] = {}
    for name, value in document.get("tts", {}).items():
        name = name.lower()
        if not isinstance(value, dict) or ("image" in value) == ("base_url" in value):
            raise ValueError(f"TTS engine {name!r} requires exactly one of image or base_url")
        if "base_url" in value:
            if "command" in value:
                command = value["command"]
                if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
                    raise ValueError("TTS command must be a nonempty array of strings")
                value["command"] = tuple(command)
            configs[name] = OpenAITtsConfig(name=name, **value)
            continue
        if not value["image"] or "api_key" in value:
            raise ValueError(f"Invalid image or API configuration for TTS proxy {name!r}")
        mounts_list: list[ProxyMount] = []
        for item in value.get("mounts", []):
            mode = item.get("mode", "ro")
            if mode not in {"ro", "rw"}:
                raise ValueError(f"TTS proxy {name!r} mount mode must be 'ro' or 'rw'")
            target = item["target"]
            if not isinstance(target, str) or not target.startswith("/"):
                raise ValueError(f"TTS proxy {name!r} mount target must be absolute")
            mounts_list.append(
                ProxyMount(
                    source=Path(item["source"]).expanduser(),
                    target=target,
                    read_only=mode == "ro",
                )
            )
        configs[name] = ProxyTtsConfig(
            name=name,
            image=value["image"],
            command=tuple(value.get("command", ())),
            mounts=tuple(mounts_list),
            environment=dict(value.get("environment", {})),
            devices=tuple(value.get("devices", ())),
            network=value.get("network", "none"),
            ipc=value.get("ipc"),
            shm_size=value.get("shm_size"),
            podman=value.get("podman", "podman"),
        )
    return configs


def configured_tts_resource(config: ProxyTtsConfig | OpenAITtsConfig) -> type[TtsResource]:
    """Bind a named backend to a class for the production injector."""
    if isinstance(config, ProxyTtsConfig):
        return configured_proxy_resource(config)
    return type(
        f"{config.name.title().replace('-', '')}OpenAITtsResource",
        (OpenAITtsResource,),
        {"speech_config": config, "__module__": __name__},
    )
