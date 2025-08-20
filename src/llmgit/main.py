# -*- coding: utf-8 -*-

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Any

import yaml
from openai import OpenAI

logger = logging.getLogger(__name__)


def main(repo_path: str, params: SimpleNamespace, prompts: SimpleNamespace) -> None:
    """
    Entry point.

    Parameters
    ----------
    repo_path : str
    params : SimpleNamespace
    prompts : SimpleNamespace

    """
    hf_endpoint_url = os.environ["HF_ENDPOINT_URL"]
    hf_api_key = os.environ["HF_API_KEY"]

    client = OpenAI(base_url=hf_endpoint_url, api_key=hf_api_key)

    git_diff = get_git_diff(repo_path)
    if not git_diff:
        logger.info("No staged changes found in the target repository.")
        sys.exit(0)

    commit_message = generate_commit_message(client, git_diff, params, prompts)
    logger.info(commit_message)


def get_git_diff(repo_path: str) -> str:
    """
    Get the staged git diff from the specified repository path.

    Parameters
    ----------
    repo_path : str

    Returns
    -------
    str

    Raises
    ------
    FileNotFoundError
        If `repo_path` does not exist.
    subprocess.CalledProcessError
        If `repo_path` is not a valid Git repository.

    """
    try:
        result = subprocess.run(
            ["git", "diff", "--staged"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout
    except FileNotFoundError:
        logger.error(f"'{repo_path}' does not exist.")
        raise
    except subprocess.CalledProcessError:
        logger.error(f"'{repo_path}' is not a valid Git repository.")
        raise


def generate_commit_message(
    client: OpenAI, git_diff: str, params: SimpleNamespace, prompts: SimpleNamespace
) -> str:
    """
    Generate the commit message.

    Parameters
    ----------
    client : OpenAI
    git_diff : str
    params : SimpleNamespace
    prompts : SimpleNamespace

    Returns
    -------
    str

    Raises
    ------
    Exception
        If calling the Hugging Face endpoint fails.

    """
    user_prompt = prompts.user_prompt_template.format(
        style_guide=prompts.style_guide, diff_text=git_diff
    )

    try:
        chat_completion = client.chat.completions.create(
            model=params.model,
            messages=[
                {"role": "system", "content": prompts.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=params.temperature,
            stream=True,
        )

        full_response = ""
        for message in chat_completion:
            if message.choices[0].delta.content is not None:
                chunk = message.choices[0].delta.content
                full_response += chunk
        return full_response.strip()

    except Exception as exception:
        logger.error(f"Calling the Hugging Face endpoint failed: {exception}")
        raise


def config_logger(config_dir_: Path) -> None:
    """
    Configure logger.

    Parameters
    ----------
    config_dir_ : Path

    """
    logging.basicConfig(
        filename=config_dir_ / "logs.log",
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def to_dict(path: Path) -> Dict[Any, Any]:
    """
    Import yaml file and convert it to a dictionary.

    Parameters
    ----------
    path : Path

    Returns
    -------
    Dict[Any, Any]

    Raises
    ------
    FileNotFoundError
        If file not found.
    IOError
        If file import fails.

    """
    try:
        with open(path, "r") as file:
            return yaml.safe_load(file.read())

    except FileNotFoundError:
        logger.error(f"{path} not found.")
        raise

    except IOError:
        logger.error(f"{path} import failed.", exc_info=True)
        raise


if __name__ == "__main__":
    repo_path_ = sys.argv[1]
    config_dir = Path(r"..\..\config")
    config_logger(config_dir)
    params_ = SimpleNamespace(**to_dict(config_dir / "params.yaml"))
    prompts_ = SimpleNamespace(**to_dict(config_dir / "prompts.yaml"))

    main(repo_path_, params_, prompts_)
