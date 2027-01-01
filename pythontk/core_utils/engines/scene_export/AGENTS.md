# pythontk/core_utils/engines/scene_export

**Role**: The data a delivery ships to its target platform: each record's one declaration (`SceneRecords`), the note at a file's head (`HandoffRecord`), the scene's store and an export's snapshot of it.

**Nav**: [← pythontk](../../../../AGENTS.md) · [← root](../../../../../AGENTS.md) · for a reader: [the deliverable format](../../../../docs/reference/formats/deliverable_format.md) · the transfer between apps: [handoff](../../handoff/AGENTS.md)

**What the data shape is for** (hold every change to these; a change names the ones it serves):

1. **Plug and play first**: a stock importer, with no tool of ours, builds the same scene with and without our parts.
2. **Standards first**: a fact a format's standard states whole is stated in that form, and nowhere else.
3. **One source of truth**: each fact has one declaration and one writer; no reader restates a rule by hand.
4. **The same data in every format**: one read returns the same records from an FBX, a GLB and a USD.
5. **Whole or not at all**: what crosses works from every format, in every reader, or is not built that way.
6. **Extra data only where necessary, and optional**: a record exists only where no standard states the fact, and every tool works without it.
7. **Self-contained**: one file per format, its media inside; an export or a push leaves nothing else behind.
8. **A note in the file**: its head says what the file is and how to set it up; no tool acts on it.
9. **One conversion path** between two formats, carrying every record.
10. **Simple, fixed at the source**: a fact is put right where it is written; code that only corrects another program is the cost to cut.
11. **Universal and future-proof**: a stand-in for a missing standard, and a correction of another program, is a `ptk.UpstreamPatch` whose probe fails the day it can go.
12. **Two sides that stand alone**: the hosts' side and an engine's side share only the file and the contracts declared here.

## Rules

- **Declared once, here**; a new private record only its own tool reads is declared on that tool's class instead (`RECORDS`), which its `SceneStoreBase.OWNERS` row gives to the store. A record's key, version, shape and nature are its `RecordSpec`. The guide, the JSON Schema and each runtime's types are generated (`m3trik/scripts/sync_scene_records.py`), never written by hand.
- **One version names one shape.** A record whose shape changes moves its version, and a reader reads one version and refuses every other with the cure ("export again"); no reader keeps a branch for an older shape. A scene's own store is saved data, read from the oldest version that says the same on (`RecordSpec.stored`): a version moved without it loses a person's bakes.
- **One base for every caller.** Every export and every import, a transfer's included, writes and reads a file the same way: a fact the format states is written and read by the shared export and import, and a correction of how a host reads or writes it applies wherever our tools do. A tool that needs more adds it in its own document (the transfer's: [handoff](../../handoff/AGENTS.md)), never by changing the base or a record for its route.
- **Pointing at an object**: a field that names one is declared in `RecordSpec.names`. Whoever makes the record states beside the name every place its host has the object at (`<field>_path`, `SceneStoreBase.record_paths`), and `StoredEntries` does for an entry the scene stores: a delivery's is of each node that carries its id (`nodes_carrying`), the copies made since too, one entry in the scene and one for each object in a file; a tool's has no id, and means the node of its name. An object has one id in a file, all places of an instance the same. The file's writer knows where each object it wrote stands (an FBX and a GLB from their own tree, a USD from its exporter's `places`, in memory), looks the places up exactly, states the id the object carries there (`<field>_id`, new with every write) and takes the places off ([`record_ids.py`](record_ids.py)). No name is searched for or respelled: what the file does not have gets no id, never another's, and is said. No place is ever in a file or a scene.
- **A preview overlays, never replaces** (CODE_STANDARD §13).
- **Fixtures are synthetic.**

**Proof**: `python tests/test_data_shape.py` holds every declared shape (each record, the frame, transport and media statements, the carriers) to `tests/data_shape.json`. A shape changed at a version it was accepted at is refused. Any other change is refused until accepted with the goals it serves: `python tests/test_data_shape.py --accept "goal <n>: <why it is better>"`, its reason kept in the baseline's ledger. `sync_scene_records.py --check`, each host's export baselines (`test_export_baselines`) and the outside reader (`m3trik/tests/outside_reader`) hold the rest.
