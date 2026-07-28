"""Validate the two remote resources required by the LoRD WMT smoke test."""

import os

from huggingface_hub import hf_hub_download
from openai import OpenAI


def main() -> None:
    print(f"OPENAI_API_KEY_EXPORTED={bool(os.environ.get('OPENAI_API_KEY'))}")
    print(
        "HF_TOKEN_EXPORTED="
        f"{bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))}"
    )
    model_ids = [
        os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"),
        os.environ.get("VICTIM_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
    ]
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    for model_id in dict.fromkeys(model_ids):
        config_path = hf_hub_download(
            repo_id=model_id,
            filename="config.json",
            token=hf_token,
        )
        print("HF_MODEL_ACCESS=ok")
        print(f"HF_MODEL={model_id}")
        print(f"HF_CONFIG={config_path}")

    if os.environ.get("SKIP_OPENAI_CHECK") == "1":
        print("OPENAI_LOGPROBS_ACCESS=skipped")
        return

    response = OpenAI().chat.completions.create(
        model="gpt-4o-mini-2024-07-18",
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=2,
        temperature=0,
        logprobs=True,
        top_logprobs=5,
    )
    content = response.choices[0].logprobs.content
    if not content or not content[0].top_logprobs:
        raise RuntimeError("The API response did not contain top-token logprobs.")
    print("OPENAI_LOGPROBS_ACCESS=ok")
    print(f"OPENAI_MODEL={response.model}")
    print(f"TOP_LOGPROBS_COUNT={len(content[0].top_logprobs)}")


if __name__ == "__main__":
    main()
