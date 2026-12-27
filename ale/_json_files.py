"""Writing and reading the JSON files of parameters, parameter sets, parameter maps and output sets."""

from __future__ import annotations

import json
import os


def write_json(data: dict, path, filename: str) -> str:
    """
    Write data as JSON to path: a file, or an existing directory (the file is then
    called filename); path None means filename in the current directory. Returns the path written.
    """
    target = filename if path is None else os.fspath(path)
    if os.path.isdir(target):
        target = os.path.join(target, filename)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return target


def read_json(path, what: str) -> dict:
    """The JSON content of path; ValueError ("'path' is not a JSON <what> file.") if it is not JSON."""
    path = os.fspath(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"'{path}' is not a JSON {what} file.") from error
