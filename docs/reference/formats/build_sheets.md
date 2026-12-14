# Build sheets

A build sheet is the procedure a production is made from (its sequence doc): a CSV file or a Google
Sheet, written by an author and reviewed by a client. The Shot Manifest reads it into shots, highlights,
fades and voice clips; other readers (a game engine's task kit) read the same sheet for their own work,
and each works without the others. This is the sheet's format: what a sheet holds so that every reader
takes it the same way, with nothing guessed. The templates declare it once, and the tables here are held
to them by `tests/test_shots_manifest_actions.py`.

## The rule

### Rows: a step, then what happens in it

A sheet is one table with two kinds of row:

- A **step row** has a Step ID and is the step alone: its name, description, narration, what the user
  reads, and where it goes by itself. It holds no action.
- An **action row** has no Step ID, belongs to the step above it, and says one thing that happens: one
  word in Action, and the cells that word takes.

| Step | Step Name | Voice | Action | Target | With | Clip | Label | To | Settings |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| `A01` | Unlock the latches | Unlock both latches with the key. | | | | | | | |
| | | | `travel` | `UNIT` | | | | | `where=VIEW_FRONT` |
| | | | `highlight` | `LATCHES` | | | | | |
| | | | `grab` | `KEY` | | | | | |
| | | | `use` | `LATCH_UPPER` | `KEY` | `A01_1` | | | |
| | | | `use` | `LATCH_LOWER` | `KEY` | `A01_2` | | | |
| | | | `return` | `KEY` | | | | | |
| `B04` | Did it light? | Did the lamp light? | | | | | | | |
| | | | `button` | | | | YES | `B05` | |
| | | | `button` | | | | NO | `B04A` | |

Every cell holds one kind of thing, and no cell's prose is read. Filtering a sheet to its step rows
gives the client's script: ID, name, voice, placard. A step row that also fills an action's cells is an
issue.

### Steps and sections

Step IDs are letters, digits and underscore, written as every tool spells them: `A01`, `IN_01`, a quiz
question `Q01`. A step ID is an identity: once used it never changes, and a step added later takes a
letter (`B03A`) rather than a renumbering, so everything pointing at a step keeps pointing at it. A row
`SECTION X: Title` starts a section, as do `INTRO`, `OUTRO` and `QUIZ` rows.

A step with no `button`, `select` or `answer` row goes on by itself once done, to its step row's To
(empty: the next step): a wrong-answer step `B04A` whose To is `B04` needs no button. A quiz question is
a step whose buttons go `next` (right) or `retry` (wrong: the step stays and says the row's `reply`
under the question, the wrong button dimmed; with `wrong=reveal` the right one is marked too).

### Order within a step

A step has three moments: as it starts, while the user acts, as it ends. Each word belongs to one (the
*Happens* column of [the words](#words); `when=` moves a button or a travel).

- **Order lives between steps.** Inside a step the user's rows are all open at once and the step waits
  for all of them (two latches, either order). To force an order between two actions, make them two
  steps.
- **A row waits for another only when it needs something from it**: its tool in hand (With), or, for a
  take no user triggers, the take named in `after=`.
- **Rows that share a moment happen top to bottom.** Row order means nothing else.

### Names

The sheet declares the names and the scene matches them: the sheet is written before the scene exists,
and the artist builds from it. In this format a name is a node's own, exactly as the scene spells it
(`KEY_GRP`), or, where two nodes share a name, the end of its path that tells it apart: the fewest names
from the node upward that no other node's path ends with (`TABLE|KEY_GRP`, never the whole path).
Nothing is inferred from a row's wording, and a name that is no node, or that two nodes answer to, is an
issue at its cell, which says the ends that tell them apart.

### Shots and takes

A shot is its step: named by the step's ID, in sheet order, as long as the step needs (its narration,
and every take its rows play). A take is what one trigger plays: a span inside its step's shot and one
clip of an export. Its name starts with its step's ID (`A02`; `A01_1`, `A01_2` where a step has several)
and, once used, never changes: a take added beside `A05` is `A05_2`. Another tool's delivery keeps its
own take names: the check warns, never refuses. A step's narration times its shot and stays the sheet's:
an export carries none of it, and what plays the step plays the sheet's file.

**Clip says which take a row belongs to.** A `use` or `play` row plays it. A look (`highlight`, `show`,
`hide`) with a Clip is keyed into that take; with none it belongs to its step. A row that moves nothing
leaves the cell empty.

A look that belongs to its step happens at the step's own moment. In a sheet played straight through
(Linear) the step is its shot, so the DCC keys the look into it. In an Interactive sheet a step waits on
its user and its takes play when they act, so the look is the task's to show as the step starts or ends,
and the DCC keys nothing for it: keyed into a take, a part that fades in for the user to pick up would
stay hidden until they had. A template says which (`step_looks`: `key` or `leave`).

The cells also say which steps have a shot: a template's **Shots** option.

| Choice | Gives |
|:---|:---|
| *Every step* | Each step a shot (every template's default: a step's narration needs its time whether or not anything moves). A step whose rows play takes holds them inside its shot; one that plays none is as long as its narration and exports no clip |
| *Steps that play a take* | A shot only for a step one of whose rows names a take: a step that moves nothing has none, and its narration is the task's to play |

A scene whose takes were cut by hand as shots of their own, before its sheet said so, is found as it
stands: Build joins a step's take shots into the step's one shot, each take keeping its frames. Where
another shot stands between them, or one is locked, they are left as they are and it says so.

### Rows a step makes

Three words are never written in Action: each step makes them of its own cells and rows, and both
manifests show them beside the rows the sheet writes (unitytk's Unity Manifest builds them), so nothing a
build makes stands without a row a person can see, set or turn off.

| Word | A step has one where | It builds |
|:---|:---|:---|
| `placard` | its Placard cell is filled, a row of it is triggered from the placard (a button, an answer), or a list is up over it (from the list's step to the one before its span ends) | the step's page on the placard, its words the Placard cell's |
| `voice` | its Voice or Audio cell is filled | the step's narration |
| `advance` | no row of it is triggered from the placard | the step going on by itself once done and heard, to its step row's To |

A course whose every step shows a page says so in its settings file, and every step then has a
`placard`. Written in Action, one of the three is refused with the cell to write instead.

### A row has a key

A row's key in its step is its object, its block, and the values of what its block declares `distinct`
(a cell or a setting); no two rows of a step share one, and a row naming several objects is a row on
each. A block that declares nothing is one to an object in a step (one to a step, where it names no
object). The key says how two rows of a block stand on one line, so a second one is configuration, never
a new word:

| Key | Blocks | Two on one line |
|:---|:---|:---|
| Label | `button`, `answer`, `check` | a choice's options, an entry's values, the items checked |
| Clip | `play` | each its own take |
| `where` | `point`, `travel` | side by side, each at its own helper (two arrows at one part, from two sides) |
| `where`, `image`, `video` | `picture` | each its own view or file |
| `after` | `use` | in turn: one object used twice in a step, the second after the first's take |
| none | `highlight`, `ghost`, `show`, `hide`, `set`, `select`, `grab`, `return`, `list` | one: a look or a state is one row with its settings |

The Unity Manifest keeps a person's edits to a row under that key (the Shot Manifest's Local Edits are
an object's), never under the row's place in its step, so a row written above it in the sheet moves no
edit onto its neighbor.

### What the check says

One check holds a sheet to its template, and every reader reports it alike: each problem is an issue at
its cell, named by the sheet's own header, with its fix.

- A word the template lacks; a cell the word does not take, or one it needs left empty; a column the
  sheet's words need and its header lacks (said once, for the sheet).
- A setting the word does not have; a value its type refuses; a required setting missing; two settings
  split by a comma (a `;` or a line splits them).
- A choice (To) going to no step; a step row going to no step; two rows that are one row
  ([above](#a-row-has-a-key)); two rows whose own helpers would share a name (one purpose, one target:
  give one its `where`).
- A take two rows play; a look or an `after` naming a take its step does not play; and, as a warning, a
  take not named for its step (its ID, or its ID and `_<n>`), and a span (`until`, `ring`) naming a step
  the sheet is past by then (what the row shows would stay).
- A step row holding an action; a `travel` naming neither a Target nor a `where`.
- A row no step reads, said with its row in the sheet: a second step of one ID, a Step cell that is
  neither a step's ID nor a section (`a02`, `A 02`, `Section C - Close`), an action row above its
  section's first step. Such a row and the rows under it are left out, never read into the step above.

Every message ends in its fix after one colon, so a tool shows the reason and the fix apart.

## Keys

### Templates

A template is a mapping file: the column headers it knows, the words its Action cells may hold, the
columns it passes through and its option defaults. Three ship built in; a user's own go in the templates
folder the Shot Manifest's column picker opens.

| Template | For | Columns |
|:---|:---|:---|
| `linear` | Animated procedures: rendered video, a web click-through | Step, Step Name, Description, Voice, Audio, Action, Target, Settings, Notes |
| `interactive` | A step-by-step task in desktop or VR (work instructions, a demo, a walk-through) | Linear's, plus Placard, With, Clip, Members, Label and To |
| `default` | Any sheet, including one written before this format | Whatever it finds; object names inferred from the prose where none are listed |

Linear and Interactive are formats a reader can hold a sheet to: a row nothing reads, or a name the
scene lacks, is an error to fix, never a guess (how strictly is each reader's setting). The tolerant
`default` template is a choice a person makes for an older sheet, never what a strict read falls back
to. Each strict template ships a starter sheet ([Example](#example)).

### Columns

| Column | Row | Holds |
|:---|:---|:---|
| Step | step | The step's ID; a row with none belongs to the step above |
| Step Name | step | Its title |
| Description | step | What happens in the step, for people: the shot's description. Never read; a step that writes none says its rows back |
| Voice | step | The narration, as spoken |
| Placard | step | (Interactive) what the user reads; empty: nothing shown |
| Audio | step | The narration's clip file, where one exists |
| Action | action | One word from the template's list (`use`, `highlight`, `button`); `Pick Up` reads as `pick_up` |
| Target | action | The parts the action is about, by scene name, one per line |
| With | action | What it is done with: the tool in hand |
| Clip | action | The take the row belongs to: the one a `use` or `play` row plays, or the one a look is keyed into |
| Members | action | What the take animates; empty: the row's Target and With |
| Label | action | The words it shows: a button's, a typed answer, a list item, a caption |
| To | both | Where it goes: `next`, a step's ID, `restart`, `exit`, `retry`. On a step row: where the step goes by itself once done (empty: the next step) |
| Settings | both | `name=value; name=value`, over the word's defaults. On a step row: the step's own, where its template declares any (`step_settings`) |
| Notes | both | Production notes for people (a step's, an object's). Never read; a sheet may leave the column out |

Step Name, Voice and Placard are what a viewer meets: free prose, never parsed, the columns a client
reviews and rewords. Header aliases are template data, so a sheet that calls its narration "Narration"
or "VO" reads the same; a header no template field takes is reported, never dropped.

A sheet is in this format when its header carries one of its own columns (Target, With, Members, Label,
To, Settings: a template's `cell_marks`); any other is [a sheet of sentences](#a-sheet-of-sentences).

### Words

Each word is declared once, in its own file (`mapping/words/<word>.json`), and a template selects the
words it reads: for each, the cells it takes and needs, its settings, the moment it happens at and the
sentence a row of it reads as (the declaration's reference is `MAPPING_FORMAT.md`, written beside a
user's templates). No code knows a word: a project's own template declares its own (its `actions`).

The words are one system in three levels: a **category** (computed, below), a **building block** (the
word: one mechanism, one plain word, one builder in each tool that runs the steps) and its **children**
(the block with settings). Two rules keep it so:

1. A block is named for what it does at its most general, in one plain word: `point`, not arrow (the
   arrow is the shape it draws today); `travel`, not teleport; `list`, not checklist.
2. A specific behavior is a child, the block with settings, never a word of its own: a new form (a
   callout in place of an arrow, a glide in place of a jump) adds a setting's value, and a project makes
   its own children by writing settings.

The Interactive template's twenty: seventeen a sheet writes in Action, and three each step makes of its
own cells and rows (`made`):

| Group | Word | Happens | Cells (needed in bold) | Settings |
|:---|:---|:---|:---|:---|
| Placard | `button` | the user | **Label**, **To** | `when` (end, start), `reply`, `wrong` (retry, reveal) |
| | `answer` | the user | **Label** (`*`: any other), **To** | |
| | `picture` | start | Target, or an `image` or a `video` alone; Label (the caption) | `until` (a span; empty: its step), `where` (the camera), `image`, `video` (a file) |
| | `list` | start | Label, an item a line | `until` (a span; empty: `done`, through the step of its last `check`) |
| | `check` | end | **Label** | |
| | `placard` | start | made from the step ([above](#rows-a-step-makes)) | |
| Interact | `select` | the user | **Target**, To | |
| | `grab` | the user | **Target** | |
| | `return` | end | **Target** | |
| | `use` | the user | **Target**, With (the tool in hand; with `trigger=near`, the part brought to its slot, needed), **Clip**, Members | `trigger` (select, hold, near), `hold` (seconds held), `release` (stop, rewind), `after` (the take of its step it waits for) |
| Hints | `highlight` | as the step starts | **Target**, Clip | `style` (pulse, auto, steady), `mark` (full, ring, border), `color`, `size` (a ring's least diameter, meters), `pulses` (times it pulses, then holds lit; -1, no limit) |
| | `point` | start | **Target** | `shape` (flat, solid), `size`, `color`, `where` (where its tip rests) |
| | `ghost` | start | **Target** | `opacity` (0.01 to 1; empty: the recipe's), `fade` (seconds), `until` (a span; empty: its step), `edge` (its rim's opacity, 0 to 1; empty: as its middle), `falloff` (how far in from its rim the grade reaches, a share of the way: 0 to 1, 0.5), `inside` (on, off) |
| Scene | `show` | start | **Target**, Clip | `fade` (seconds; 0: at once) |
| | `hide` | as the step ends | **Target**, Clip | `fade` |
| | `set` | start | **Target** | `state` (required), `flash` (seconds per flash) |
| | `play` | start | **Clip**, **Members** | `after` (the take it follows), `speed` |
| | `travel` | start | Target, what the user is brought to face; or `where` alone | `when` (start, end), `ring` (a span), `where` (the viewpoint) |
| | `voice` | start | made from the step ([above](#rows-a-step-makes)) | |
| | `advance` | end | made from the step ([above](#rows-a-step-makes)): its To is the step row's; its chip `hidden` in both manifests' tables until it needs a look | |

Each word's group is computed from its primitives (its `acts`: what starts it, what it does, what it
shows, and where each acts), never declared: **Placard** holds what the placard offers and shows,
**Interact** what the user does to the scene and the hand, **Hints** what marks an object until its span
ends, **Scene** what the scene does by itself. A comment for people is no word: it goes in the Notes
column.

Each block's children, as its file lists them (`children`), are read alike by both manifests' `+` menus,
the chips, the search and this table. A row is a child when it has what the child sets; a value left
open (*the row's*) is the row's to give:

| Block | Child | Made by |
|:---|:---|:---|
| `highlight` | glow; a ring around it; an outline | `mark=full`; `mark=ring`; `mark=border` |
| | pulsing; steady; a set number of pulses | `style=pulse`; `style=steady`; `pulses=` the row's |
| `point` | flat arrow; solid arrow; at a spot an artist placed | `shape=flat`; `shape=solid`; `where=` the row's |
| `ghost` | at an opacity; clear in the middle, framed at its rim | `opacity=` the row's; `edge=` the row's |
| | outer shell only; across steps | `inside=off`; `until=` the row's |
| `select` | to a named step | To, the row's |
| `use` | click; press and hold; held for a time | `trigger=select`; `trigger=hold`; `trigger=hold` and `hold=` the row's |
| | place a part in its slot; with a tool in hand; held, rewinding when let go; after another take of its step | `trigger=near`; With, the row's; `trigger=hold` and `release=rewind`; `after=` the row's |
| `button` | next; go to a step; restart; exit; a wrong answer | To `next`; To, the row's; To `restart`; To `exit`; To `retry` |
| | shown as the step starts | `when=start` |
| `answer` | one value; any other value | Label, the row's; Label `*` |
| `picture` | an image; a video; from a camera an artist placed | `image=`, `video=`, `where=`, each the row's |
| `list` | up until a named step | `until=` the row's |
| `show`, `hide` | at once | `fade=0` |
| `set` | flashing | `flash=` the row's |
| `play` | after another clip; faster or slower | `after=`, `speed=`, each the row's |
| `travel` | after Next; with a ring where they will stand | `when=end`; `ring=` the row's |

A chip says a row as its block, the take it plays where its Clip names one, the child it is, and the key
that tells it from the line's other rows of its block ([above](#a-row-has-a-key)): `Use A01_1`, `Use A07
hold`, `Highlight ring`, `Point VALVE_BACK`, `Use B02_2 after B02_1`, `Button 'YES' → B05`. A row that
is several children names each in the block's order, between commas, since a child's name can be two
words: `Travel after next, ring`. A block also lists the words people use for it (`aka`) and those a
sheet once wrote for it (`former`): a search finds the block by any of them, a child by its name too,
and a sheet that writes a former word is told the block and the setting to write. The converter
(unitytk's `sheet.convert`) renames a former word in place, once: `arrow` and `indicate` are `point`, `take` is
`grab`, `tick` is `check`, `teleport` is `travel`, `pip` and `display` are `picture`, `checklist` is
`list`, and the fades are `show` and `hide`.

The Linear template declares the four the Shot Manifest keys (`highlight`, `show`, `hide`, `ghost`), and
a row with a Target and no Action lists a member of the step's shot that nothing is keyed on. A word a
reader does not build is left alone: the Shot Manifest keys the four and reads the rest as the step's
script.

A **ghost** (`ghost | DOOR`, the ghosted view of technical illustration) makes a part see-through for
its span so what is behind it shows: the door ghosted while the filter behind it is highlighted. The
part stays present at its `opacity` (by default the effect recipe's `ghost_opacity`, 0.25), ramping
there and back over its `fade`; an `edge` frames its rim while its middle clears, and `inside=off` keeps
its inner panels from showing through. In a task its span is its step, or with `until` until a named
step starts; it names no take, since it shows what the user is about to do. In a Linear sheet it is
keyed into its step's shot.

Every row is also said back as a sentence made from its cells ("Selecting LATCH_UPPER with KEY in hand
plays A01_1"), which the Shot Manifest shows as the step's description, so a person reads the procedure
without anyone writing it twice.

### Settings

A word combines five parts: what starts it (a trigger), what must be true first (a requirement: its tool
in hand, a take finished), what it does (an effect), what a shown thing looks like (a look) and where a
placed thing sits (a place). A setting belongs to its part, so a name means one thing in every word.
Each setting is declared once (`mapping/words/_settings.json`; a template's `settings` adds those of its
own words): its type, its part (its `primitive`) and its bounds. A word lists the ones it takes, each
with only its own choices, default and whether it is required, and a word that restates a setting
otherwise is refused:

| Part | Its settings |
|:---|:---|
| Trigger | `when` (start or end, where a word may move), `trigger` (select, hold, near), `hold` (seconds a press is held), `release` (what a held take does when let go: stop, or rewind to its start) |
| Requirement | `after` (a take of the step that must finish first); the tool in hand is the row's With |
| Effect | `state`, `flash` (seconds per flash: lit the first half, dark the second; empty, steady), `speed`, `reply`, `wrong` (retry: the user tries again; reveal: the right answer is marked too) |
| Look | `until` and `ring` (a shown thing's span), `color`, `size`, `style` (pulse, the default; auto: pulsing only on what the user acts on, steady where they only look; steady), `shape` (a pointer's: flat, solid), `mark` (full: the part itself glows, the default; ring: round a small part; border: round a region), `pulses` (beats before it holds lit to its span's end; -1, the default: as long as it shows; 0: steady), `fade` (seconds), `opacity` (the level a ghost holds), `edge`, `falloff` and `inside` (a ghost's shape), `image` and `video` (a file a picture shows) |
| Place | `where`: the object a placing word happens at (a viewpoint, the spot a pointer's tip rests at, a camera), used exactly as it stands; never a position or a hint. Empty: the row's own helper (below) |

The Shot Manifest keys a look by the scene's effect recipe, with a row's own fade, opacity and pulses
over it. A row giving a look setting the recipe has no field for (`color`, `size`, `style`, `shape`,
`mark`, a ghost's `edge`, `falloff` and `inside`), other than its word's default, is built whole by the
tool that runs the steps; on a Linear sheet, where no such tool follows, it is keyed as the recipe has
it, and the Shot Manifest says which of its looks it does not key.

A row with no `where` gets its own helper, named from what the step says, alike in every tool:
`CAM_<step>_<target>` for a picture, `VIEW_<step>_<target>` for a viewpoint, `POINT_<step>_<target>` for
a pointer's tip. The target is its node's own name or, where another target of the step ends with that
name, the fewest names of its path no other ends with (`PANEL|LATCH` beside `DOOR|LATCH`:
`CAM_A01_PANEL_LATCH`). Two rows of one purpose about one target in a step must name theirs. The Shot
Manifest's build makes a helper the scene lacks under that name (a camera for a picture, a locator for a
viewpoint or a pointer's tip) at a first pose, there to be moved, and never moves one the scene has; a
reader that runs the steps takes the delivered one, else makes its own under the same name.

A value is held to its setting's type: text, number, integer (`3`, `-1`), flag (`on`, `off`), choice,
color (`#rgb` or `#rrggbb`), clip (a take its step plays), step (a step's ID), span, object (one
object's exact name, or the end of its path where two share it), state (a state of its targets'
indicator light, as the delivery's emissive groups name them: `off`, `amber`). A **span** says how long
a shown thing lasts: `step` (while its step runs), a step's ID (until that step starts), or, for a word
another completes, `done` (a list: through the step of its last `check`). So no second row is written to
hide it: a picture's `until=B06`, a viewpoint's ring `ring=step`. Left empty, a span is its word's
default: a picture and the hints last their step, a list until it is done.

## Example

Each strict template ships a starter sheet, a small task that uses every word the template declares and
reads with nothing to report: [interactive.csv](../../../pythontk/core_utils/engines/shots/manifest/mapping/starters/interactive.csv) and
[linear.csv](../../../pythontk/core_utils/engines/shots/manifest/mapping/starters/linear.csv). `python -m pythontk ops apply sheet.new out=<file.csv>
template=interactive` (or `linear`) writes a copy to fill, never replacing a file.

## Versions

A reader takes an older sheet as it is and says what to write instead: an older `Step Contents` header
reads as Description, a dotted step ID (`B03.5`, shot `B03_5`) as the step it names, and a word a sheet once wrote (a
block's `former`) as its block and setting. unitytk's `sheet.convert` rewrites a sheet in the format once.

### A sheet of sentences

A sheet with none of the format's own columns is read by its sentences, one action per row, until it is
rewritten in the format.

| Column | Holds |
|:---|:---|
| Step Contents | One action per row, in the sheet's phrasing |
| Asset Names | The row's objects by their scene names, one per line in the cell |
| Action | (Interactive) the row's action from a short list, for a row whose wording no phrase reads |
| Animation Clip Names | (Interactive) the take the row plays |
| Text On Placard | (Interactive) what the user reads during the step |
| Hint | (Interactive) guidance, one line each: `-Bouncing arrow pointing at ...` |

The phrases the Shot Manifest knows are its behavior templates' (`highlight`, `show`, `hide`), found
anywhere in a row, in the order the row says them:

| Phrase | Keys |
|:---|:---|
| `Highlight <objects>` | A highlight across the step |
| `<object> fades in` | `show`: a fade in at the step's start |
| `<object> fades out` | `hide`: a fade out at the step's end |

Names here are matched, not exact: scene names are `UPPER_CASE` with underscores (`RED_DOOR_LOCKS`), the
build suffixes `_GRP`, `_GEO`, `_LOC` and the like are ignored (`KEYS` names the chain `KEYS_GRP > KEYS
> KEYS_GEO`), and a row's words are matched only against the names that row lists. The inline-name
pattern, the build suffixes, the viewpoint pattern and the pointer pattern are each reader's own name
rules, data beside the reader. A reader's own phrases (a task kit's: taking a tool, playing a take,
branching) are in its own documentation.

### A sheet written before the format

The `default` template reads it as it is: object names inferred from the prose where the asset cells are
empty, either step-ID style. A reader's converter rewrites it in the format once (a step's own row, then
a row per action, each cell filled, a dotted ID respelled with a letter, what it could not decide listed
by cell); a person reviews that once, and the strict template then reports whatever is left.

## Links

- [Shot Manifest](https://github.com/m3trik/tentacle/blob/main/docs/tools/shot_manifest.md): the DCC reader, which builds the shots
- [unitytk's tasks](https://github.com/m3trik/unitytk/blob/main/docs/reference/tasks.md): the game-engine reader, which builds the task
- The templates: [`mapping/`](../../../pythontk/core_utils/engines/shots/manifest/mapping/) (`linear.json`, `interactive.json`, `default.json`)
