"""Transcribe an audio file with the app's forced-alignment ASR backend.

Uses the production injector, so the backend and model follow ProductionConfig
exactly as a render would. Prints the transcript and optionally writes it to
--output. The cache directory follows the app convention for the audio file.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from carthage.dependency_injection import AsyncInjector

from radio_drama.cache import CACHE_DIRECTORY_KEY, cache_directory_for_output
from radio_drama.config import ProductionConfig
from radio_drama.forced_alignment.base import ForcedAlignmentResource
from radio_drama.init import radio_drama_injector


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with the app ASR backend.")
    parser.add_argument("audio", type=Path, help="Audio file to transcribe.")
    parser.add_argument("--output", type=Path, default=None, help="Write the transcript here.")
    parser.add_argument("--language", default="en", help="Spoken language code.")
    parser.add_argument("--alignment-backend", choices=("whisperx", "qwen"), default="qwen")
    args = parser.parse_args(argv)

    async def runner() -> None:
        config = ProductionConfig(
            alignment_backend=args.alignment_backend,
            alignment_language=args.language,
        )
        injector = radio_drama_injector(config=config, event_loop=asyncio.get_running_loop())
        injector.add_provider(CACHE_DIRECTORY_KEY, cache_directory_for_output(args.audio))
        try:
            ainjector = injector(AsyncInjector)
            resource = await ainjector.get_instance_async(ForcedAlignmentResource)
            text = await resource.transcribe_audio_sample(args.audio)
        finally:
            injector.close()
        if args.output is not None:
            args.output.write_text(text + "\n")
        print(text)

    asyncio.run(runner())


if __name__ == "__main__":
    main()