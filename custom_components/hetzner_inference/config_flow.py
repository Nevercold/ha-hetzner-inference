"""Config flow for the Hetzner Inference API integration."""

from collections.abc import Mapping
import logging
from typing import Any, override

from openai import AsyncOpenAI, AuthenticationError, OpenAIError
import probatio

from homeassistant.config_entries import (
    SOURCE_USER,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_MODEL, CONF_PROMPT
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.selector import (
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from . import HetznerInferenceConfigEntry
from .const import BASE_URL, DOMAIN, RECOMMENDED_CONVERSATION_OPTIONS

_LOGGER = logging.getLogger(__name__)

# The model list does not tell chat and embedding models apart
EMBEDDING_MODELS = {"baai/bge-m3"}

STEP_USER_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(probatio.Secret(CONF_API_KEY)): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        )
    }
)


class CannotConnect(HomeAssistantError):
    """Error to indicate we cannot connect to the API."""


class InvalidAuth(HomeAssistantError):
    """Error to indicate the token is invalid."""


async def _get_models(hass: HomeAssistant, api_key: str) -> list[str]:
    """Fetch the chat models the token can use."""
    client = AsyncOpenAI(
        base_url=BASE_URL,
        api_key=api_key,
        http_client=get_async_client(hass),
    ).with_options(timeout=10.0)
    try:
        models = [model async for model in client.models.list()]
    except AuthenticationError as err:
        raise InvalidAuth from err
    except OpenAIError as err:
        raise CannotConnect from err

    # Lowercase aliases share the root of the model they point to
    by_root: dict[str, str] = {}
    for model in models:
        if model.id.lower() in EMBEDDING_MODELS:
            continue
        root = (model.model_extra or {}).get("root", model.id)
        if root not in by_root or by_root[root].islower():
            by_root[root] = model.id
    return sorted(by_root.values())


class HetznerInferenceConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for the Hetzner Inference API."""

    VERSION = 1

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: HetznerInferenceConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this handler."""
        return {
            "ai_task_data": AITaskDataFlowHandler,
            "conversation": ConversationFlowHandler,
        }

    async def _async_validate(self, api_key: str) -> dict[str, str]:
        """Validate the token and return any errors."""
        try:
            await _get_models(self.hass, api_key)
        except InvalidAuth:
            return {"base": "invalid_auth"}
        except CannotConnect:
            return {"base": "cannot_connect"}
        except Exception:
            _LOGGER.exception("Unexpected exception")
            return {"base": "unknown"}
        return {}

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            self._async_abort_entries_match({CONF_API_KEY: user_input[CONF_API_KEY]})
            if not (errors := await self._async_validate(user_input[CONF_API_KEY])):
                return self.async_create_entry(
                    title="Hetzner Inference API", data=user_input
                )
        return self.async_show_form(
            step_id="user",
            data_schema=STEP_USER_DATA_SCHEMA,
            errors=errors,
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Handle re-authentication."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm re-authentication."""
        errors: dict[str, str] = {}
        if user_input is not None:
            if not (errors := await self._async_validate(user_input[CONF_API_KEY])):
                return self.async_update_reload_and_abort(
                    self._get_reauth_entry(), data_updates=user_input
                )
        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=STEP_USER_DATA_SCHEMA,
            errors=errors,
        )


class ModelSubentryFlowHandler(ConfigSubentryFlow):
    """Handle the subentry flows that pick a model."""

    recommended_options: dict[str, Any] = {}

    def __init__(self) -> None:
        """Initialize the subentry flow."""
        self.options: dict[str, Any] = {}

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == SOURCE_USER

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """User flow to create a subentry."""
        self.options = self.recommended_options.copy()
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage the subentry configuration."""
        entry = self._get_entry()
        if entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        if user_input is not None:
            if not user_input.get(CONF_LLM_HASS_API):
                user_input.pop(CONF_LLM_HASS_API, None)
            if self._is_new:
                return self.async_create_entry(
                    title=user_input[CONF_MODEL], data=user_input
                )
            return self.async_update_and_abort(
                entry,
                self._get_reconfigure_subentry(),
                title=user_input[CONF_MODEL],
                data=user_input,
            )

        try:
            models = await _get_models(self.hass, entry.data[CONF_API_KEY])
        except InvalidAuth:
            return self.async_abort(reason="invalid_auth")
        except CannotConnect:
            return self.async_abort(reason="cannot_connect")
        except Exception:
            _LOGGER.exception("Unexpected exception")
            return self.async_abort(reason="unknown")

        return self.async_show_form(
            step_id="init",
            data_schema=probatio.Schema(
                {
                    probatio.Required(
                        CONF_MODEL, default=self.options.get(CONF_MODEL)
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                SelectOptionDict(value=model, label=model)
                                for model in models
                            ],
                            mode=SelectSelectorMode.DROPDOWN,
                            sort=True,
                        ),
                    ),
                    **self._extra_schema(),
                }
            ),
        )

    def _extra_schema(self) -> dict[Any, Any]:
        """Return the fields shown after the model."""
        return {}


class AITaskDataFlowHandler(ModelSubentryFlowHandler):
    """Handle AI task subentry flow."""


class ConversationFlowHandler(ModelSubentryFlowHandler):
    """Handle conversation subentry flow."""

    recommended_options = RECOMMENDED_CONVERSATION_OPTIONS

    @override
    def _extra_schema(self) -> dict[Any, Any]:
        """Return the prompt and the LLM API fields."""
        hass_apis = [
            SelectOptionDict(label=api.name, value=api.id)
            for api in llm.async_get_apis(self.hass)
        ]
        if suggested_llm_apis := self.options.get(CONF_LLM_HASS_API):
            valid_api_ids = {api["value"] for api in hass_apis}
            self.options[CONF_LLM_HASS_API] = [
                api for api in suggested_llm_apis if api in valid_api_ids
            ]

        return {
            probatio.Optional(
                CONF_PROMPT,
                description={
                    "suggested_value": self.options.get(
                        CONF_PROMPT, RECOMMENDED_CONVERSATION_OPTIONS[CONF_PROMPT]
                    )
                },
            ): TemplateSelector(),
            probatio.Optional(
                CONF_LLM_HASS_API,
                default=self.options.get(CONF_LLM_HASS_API, []),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=hass_apis,
                    multiple=True,
                    mode=SelectSelectorMode.LIST,
                )
            ),
        }
