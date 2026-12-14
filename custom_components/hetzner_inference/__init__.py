"""The Hetzner Inference API integration."""

from openai import AsyncOpenAI, AuthenticationError, OpenAIError

# The client imports its resources lazily on first use, which would happen
# inside the event loop. Import them with the integration instead.
from openai.resources.chat import AsyncChat  # noqa: F401
from openai.resources.models import AsyncModels  # noqa: F401

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.httpx_client import get_async_client

from .const import BASE_URL, DOMAIN

PLATFORMS = [Platform.AI_TASK, Platform.CONVERSATION]

type HetznerInferenceConfigEntry = ConfigEntry[AsyncOpenAI]


async def async_setup_entry(
    hass: HomeAssistant, entry: HetznerInferenceConfigEntry
) -> None:
    """Set up Hetzner Inference API from a config entry."""
    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key=entry.data[CONF_API_KEY],
        http_client=get_async_client(hass),
    )
    try:
        async for _ in client.with_options(timeout=10.0).models.list():
            break
    except AuthenticationError as err:
        raise ConfigEntryAuthFailed(
            translation_domain=DOMAIN, translation_key="invalid_auth"
        ) from err
    except OpenAIError as err:
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN, translation_key="cannot_connect"
        ) from err

    entry.runtime_data = client

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    entry.async_on_unload(entry.add_update_listener(_async_update_listener))


async def _async_update_listener(
    hass: HomeAssistant, entry: HetznerInferenceConfigEntry
) -> None:
    """Reload the entry when a subentry changes."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(
    hass: HomeAssistant, entry: HetznerInferenceConfigEntry
) -> None:
    """Unload Hetzner Inference API."""
    await hass.config_entries.async_unload_platforms_or_raise(entry, PLATFORMS)
