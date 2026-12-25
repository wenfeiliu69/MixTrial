"""Gemini chat generator for the hosted model."""

import os

from fastapi import HTTPException


def generator():
    if not os.getenv("GOOGLE_API_KEY") or not os.getenv("GEMINI_MODEL"):
        raise HTTPException(503, "Configure the hosted model and server-side key")
    from haystack_integrations.components.generators.google_genai import (
        GoogleGenAIChatGenerator,
    )

    return GoogleGenAIChatGenerator(
        model=os.environ["GEMINI_MODEL"],
        generation_kwargs={"temperature": 0},
        timeout=60,
    )
