# Hetzner Inference API for Home Assistant

Use the models of the Hetzner Inference API in Home Assistant.

## What it does

- **Conversation agent**: use a model as the voice assistant, optionally with
  control over your exposed devices through the Assist API.
- **AI task**: use a model in automations with the `ai_task.generate_data`
  action, for plain text or structured data. Image attachments work with models
  that accept images.

Reasoning is set to low, the default of the models is too slow for voice.

## Models

The model list comes from the API, embedding models and aliases are left out.
At the time of writing:

| Model | Images |
| --- | --- |
| `zai-org/GLM-5.3-Flash` | yes |
| `zai-org/GLM-5.3` | no |
| `Aleph-Alpha/Kolibri-1` | no |

For camera snapshots and similar tasks pick `zai-org/GLM-5.3-Flash`.

## Installation

Add this repository to the Home Assistant Marketplace:

[![Open your Home Assistant instance and open a repository inside the Home Assistant Marketplace.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Nevercold&repository=ha-hetzner-inference&category=integration)

Or copy `custom_components/hetzner_inference` into the `custom_components`
folder of your configuration and restart Home Assistant.

## Setup

1. Create an Inference token in the Hetzner Console. You can set a cost cap
   there.
2. In Home Assistant go to **Settings > Devices & services > Add integration**
   and search for **Hetzner Inference API**.
3. Enter the token.
4. On the integration page, add a conversation agent or an AI task and pick a
   model. You can add as many as you like.

To use the conversation agent for voice, select it in **Settings > Voice
assistants**.

## Example

```yaml
action: ai_task.generate_data
data:
  task_name: Doorbell
  entity_id: ai_task.zai_org_glm_5_3_flash
  instructions: Is there a parcel in front of the door?
  structure:
    parcel:
      selector:
        boolean:
  attachments:
    - media_content_id: media-source://camera/camera.doorbell
      media_content_type: image/jpeg
response_variable: result
```

## License

Apache 2.0, see [LICENSE](LICENSE).
