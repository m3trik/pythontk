# !/usr/bin/python
# coding=utf-8
"""Handoff -- the generic kit for driving another app with a scripted payload.

One family, formerly five flat ``core_utils`` modules:

* :mod:`.app_handoff` -- the Template-Method / Strategy bridge: ``HandoffBridge``,
  ``HandoffRequest``, ``Payload``, the ``Deliverer`` strategy and the carrier
  vocabulary (``CARRIER_*``, ``RIG_MODES``).
* :mod:`.script_launch` -- the bridge whose delivery is a script: ``ScriptLaunchSpec``,
  ``ScriptLaunchBridge`` and its two deliverers (launch the app on a rendered
  script, or run one and wait for what it writes).
* :mod:`.script_template` -- ``ScriptTemplate``: on-disk templates with ``__KEY__``
  slots and their declared modes (``SEND_TO`` / ``SAVE_AS`` / ``ROUND_TRIP``).
* :mod:`.script_run` -- ``ScriptRunner`` / ``ScriptRunResult`` / ``ProgressRelay``:
  run a script, collect its artifact.
* :mod:`.manifest` -- ``HandoffManifest``: what a payload's format has no form for, at its head.
* :mod:`.manifest_plan` -- ``ManifestPlan``: ordered, gated replay of its sections.
* :mod:`.scene_unit` -- ``SceneUnit``: the unit a scene is worked in, from one app to another;
  ``SceneImage``: the size of its image; ``SceneColors``: how its colors are managed.
* :mod:`.transfer_options` -- ``TransferOptions``: what a person may choose of a scene that crosses,
  its names and defaults, read by every door.
* :mod:`.handoff_scope` -- ``HandoffScope``: the Scope words (``selected`` / ``all`` /
  ``visible``) and their precedence, over lookups each host supplies.

Generic by design (pythontk is app-agnostic): the app-specific halves live with
their consumers. The classes and the mode/carrier vocabulary are registered at
the pythontk root -- another package imports ``from pythontk import
HandoffBridge, ScriptTemplate, SEND_TO``, never these module paths.
"""
