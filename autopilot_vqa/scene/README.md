# Scene Plugin Environment Variables

Step2 VLM plugins support both new and legacy environment variable prefixes:

- Preferred:
  - `AUTOPILOT_VQA_IMAGE_VLM_PLUGIN=module:function`
  - `AUTOPILOT_VQA_VIDEO_VLM_PLUGIN=module:function`
- Backward-compatible aliases (legacy):
  - `IFINDER_IMAGE_VLM_PLUGIN=module:function`
  - `IFINDER_VIDEO_VLM_PLUGIN=module:function`

The preferred `AUTOPILOT_VQA_*` names are consistent with the repository package.
Legacy `IFINDER_*` variables are still accepted for compatibility.
