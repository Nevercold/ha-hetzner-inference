"""Constants for the Hetzner Inference API integration."""

import logging

from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import llm

DOMAIN = "hetzner_inference"
LOGGER = logging.getLogger(__package__)

BASE_URL = "https://inference.hetzner.com/v1"

# The models default to the highest reasoning effort, which is too slow for voice
REASONING_EFFORT = "low"

RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
}
