# !/usr/bin/python
# coding=utf-8
"""``IssueReview``: what is wrong with a result, place by place, and what became of each.

A number says how far off a result is; it goes down while a shape stays wrong. A list of what is
wrong, where and of which kind steers better, so this keeps one. An agent or a person marks what
they see beside the source. A check only suggests: what it reports is no issue until someone
confirms it.

    review = ptk.IssueReview.open("reviews/alternator.review.json")
    review.mark("swapped", "the fins stand out", box=(326, 1002, 384, 1062), version="v3")
    review.suggest(ptk.ShapeCheck(points, faces).compare(*changed).issues, "ShapeCheck", version="v3")
    review.confirm(2)
    review.reject(3, "only a shadow")
    review.picture("photo.png", "v3.png").save("v3_marks.png")
    review.save()

**Suggestions improve with use.** The other reviews in the same folder are read along with it: a
kind of suggestion that keeps proving wrong is held back by itself, and a finder that was changed is
tried on everything judged before (:class:`~pythontk.core_utils.review.issue_record.IssueRecord`).
So the reviews of one kind of work belong in one folder.

**The basic shapes come first.** A bar built as two pads stays wrong at every size, so the first
draft is looked at for that alone, and no size is tuned while :attr:`IssueReview.rebuild` holds a mark.

A place is a box in a picture or in space, or the name of an object, so the same review serves a
mesh beside a photo, a bake, a layout or a rig. The confirmed marks are
:class:`~pythontk.core_utils.operation_catalog.outcome.Issue` records, as every check reports.
"""

import difflib
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.core_utils.review.issue_mark import IssueMark
from pythontk.core_utils.review.issue_record import IssueRecord, IssueTrust
from pythontk.core_utils.schema_spec import SchemaSpec
from pythontk.file_utils._file_utils import FileUtils

if TYPE_CHECKING:
    from PIL import Image

_field = SchemaSpec.spec_field


class _IssueReviewInternal(SchemaSpec):
    """The parts of :class:`IssueReview` no caller needs."""

    #: The color a mark is drawn in: read on a gray render and on a photo.
    INK = (255, 170, 60)

    def _known(self, kind: str) -> str:
        """*kind*, where it is one."""
        if kind not in self.kinds:
            near = difflib.get_close_matches(kind, self.kinds, 1)
            hint = f", did you mean {near[0]!r}?" if near else "."
            raise ValueError(f"No kind of issue is named {kind!r}{hint} add_kind(name, what it says) makes a new one.")
        return kind

    def _made(self, **fields: Any) -> IssueMark:
        """A mark with the next number, checked."""
        mark = IssueMark(id=1 + max((mark.id for mark in self.marks), default=0), **fields)
        IssueMark.validate(mark.to_dict()).raise_if_errors("mark: ")
        return mark

    @staticmethod
    def _says_right(mark: IssueMark) -> str:
        """Why what is suggested in the place of *mark* is rejected."""
        return mark.note or f"mark {mark.id} says it is right"

    def _turn(self, number: int, state: str, *of: str) -> IssueMark:
        """The mark of that number, moved to *state* where it is in one of *of*."""
        mark = self.get(number)
        if mark.state not in of:
            raise ValueError(f"Mark {number} is {mark.state}, not {' or '.join(of)}.")
        mark.state = state
        return mark

    @staticmethod
    def _named(version: Any) -> str:
        """*version*, where it is a name."""
        if not isinstance(version, str):
            raise ValueError(f"A version is told by its name, such as 'v3', not {version!r}.")
        return version

    def _covering(self, new: IssueMark, version: str) -> Optional[IssueMark]:
        """The mark that already answers what *new* suggests of *version*, one that says no more than
        that the place is right last."""
        for mark in sorted(self.marks, key=lambda mark: mark.state == "right"):
            any_kind = mark.state in ("open", "back", "right")
            same_kind = mark.state != "fixed" and new.kind in (mark.kind, *mark.suggested)
            # what is right of a place stays so; what is right of the whole was said of that version
            bound = mark.sound and not mark.box and version not in mark.versions
            if (any_kind or same_kind) and not bound and mark.meets(new):
                return mark
        return None

    @classmethod
    def _pictured(cls, side: Any) -> "Image.Image":
        """A path, an image or an array (whole numbers to 255, or fractions of 1) as an RGB image."""
        from PIL import Image

        from pythontk.img_utils._img_utils import ImgUtils

        if hasattr(side, "__array_interface__") and not isinstance(side, Image.Image):
            if side.dtype.kind == "f":
                side = (side.clip(0, 1) * 255).round()
            side = Image.fromarray(side.astype("uint8"))
        return ImgUtils.ensure_image(side, "RGB")

    @classmethod
    def _stem(cls, path: str) -> str:
        """The name of the review in the file *path*, without its ending."""
        name = os.path.basename(path)
        if not name.endswith(cls.SUFFIX):
            raise ValueError(f"A review is kept in a file named '<subject>{cls.SUFFIX}', not {name!r}.")
        return name[: -len(cls.SUFFIX)]

    @classmethod
    def _read(cls, path: str) -> "IssueReview":
        """The review in a file.

        Raises:
            ValueError: The file holds none.
        """
        data = FileUtils.read_json(path)
        found = cls.validate(data)
        if found.ok and data["format"] > cls.FORMAT:
            found.errors.append(f"format {data['format']} is newer than this pythontk's {cls.FORMAT}")
        found.raise_if_errors(f"{path}: ")
        review = cls.from_dict(data)
        try:
            for mark in review.marks:
                if mark.kind or mark.state != "right":
                    review._known(mark.kind)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        review.path = path
        return review


@dataclass
class IssueReview(_IssueReviewInternal):
    """A review of one result (see the module docstring).

    Parameters:
        subject: What is reviewed.
    """

    TYPED = True

    #: The format this pythontk writes; a newer one is refused.
    FORMAT = 1
    #: How a review's file name ends: how the others in its folder are known.
    SUFFIX = ".review.json"
    #: The file it is kept in, once it has one.
    path = ""
    #: Other reviews whose judgments count for what is suggested here; :meth:`open` reads those of the
    #: folder. Neither of these two is annotated, so neither is part of the document.
    others = ()

    subject: str = _field(help="What is reviewed.", required=True, default="", example="alternator")
    format: int = _field(help="The document's format version.", required=True, default=FORMAT, example=1)
    own_kinds: Dict[str, str] = _field(
        key="kinds",
        help="The kinds of issue it has beside the common ones, and what each says.",
        default_factory=dict,
        example={"clipped": "cut off by a part in front of it"},
    )
    runs: List[Dict[str, str]] = _field(
        help="Which finder looked at which version, so that what it did not see counts too.",
        default_factory=list,
        example=[{"finder": "ShapeCheck", "version": "v3"}],
    )
    work: List[Dict[str, Any]] = _field(
        help="What each version took to make: its minutes, about how many tokens, and what was done.",
        default_factory=list,
        example=[{"version": "v3", "minutes": 12.5, "tokens": 48000, "note": "the bars"}],
    )
    marks: List[IssueMark] = _field(help="Every place marked or suggested.", nested=[IssueMark], default_factory=list)

    # -- keeping ----------------------------------------------------------
    @classmethod
    def open(cls, path: str, subject: str = "") -> "IssueReview":
        """The review kept in *path*, or a new one that :meth:`save` will put there, taught by the
        others in its folder.

        Parameters:
            path: A file named ``<something>.review.json``.
            subject: What a new one reviews; its file's name where left out.

        Raises:
            ValueError: The name ends otherwise, or a file in the folder holds no review.
        """
        path = os.path.abspath(path)
        folder, name = os.path.split(path)
        stem = cls._stem(path)
        review = cls._read(path) if os.path.exists(path) else cls(subject or stem)
        review.path = path
        own = os.path.normcase(name)  # where a file's name has no case, this is one file
        review.others = [
            other for other in cls.read_folder(folder) if os.path.normcase(os.path.basename(other.path)) != own
        ]
        return review

    @classmethod
    def read_folder(cls, folder: str) -> List["IssueReview"]:
        """Every review kept in *folder*, for a record of them all."""
        names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
        return [cls._read(os.path.join(folder, name)) for name in names if name.endswith(cls.SUFFIX)]

    def save(self, path: str = "") -> str:
        """Write it to *path*, or where it was opened from, and return that path.

        Raises:
            ValueError: It has no path, or one :meth:`open` would not find it by.
        """
        path = os.path.abspath(path) if path else self.path
        if not path:
            raise ValueError("This review has no file yet: save(path) gives it one.")
        self._stem(path)
        self.path = path
        FileUtils.write_json(self.path, self.to_dict())
        return self.path

    # -- marking ----------------------------------------------------------
    @property
    def kinds(self) -> Dict[str, str]:
        """Every kind a mark here can be of, and what it says."""
        return {**IssueMark.KINDS, **self.own_kinds}

    def add_kind(self, name: str, says: str) -> str:
        """Add a kind of issue the common ones do not cover.

        Raises:
            ValueError: It is a common one, which keeps its meaning.
        """
        if name in IssueMark.KINDS:
            raise ValueError(f"{name!r} is a common kind: {IssueMark.KINDS[name]}.")
        self.own_kinds[name] = says
        return name

    def get(self, number: int) -> IssueMark:
        """The mark of that number."""
        for mark in self.marks:
            if mark.id == number:
                return mark
        raise KeyError(f"No mark {number} in the review of {self.subject}.")

    def mark(self, kind: str, note: str = "", *, box: Sequence[float] = (), on: str = "", version: str = "") -> IssueMark:
        """Mark a fault. What was suggested at that place is answered by it.

        Parameters:
            kind: One of :attr:`kinds`.
            note: What is wrong, in words.
            box: Where: ``(left, top, right, bottom)`` in the picture's pixels, or a low and a high
                corner in space. None: the whole of *on*.
            on: The object, or the picture, it is in.
            version: The version of the result it was seen in.
        """
        mark = self._made(kind=self._known(kind), note=note, box=list(box), on=on, version=version)
        for other in [other for other in self.marks if other.state in ("suggested", "held") and mark.meets(other)]:
            for finder, kinds in other.found.items():
                mark.found[finder] = sorted({*mark.found.get(finder, ()), *kinds})
            self.marks.remove(other)
        self.marks.append(mark)
        return mark

    def right(self, note: str = "", *, box: Sequence[float] = (), on: str = "", version: str = "") -> IssueMark:
        """Mark a place that is as it should be: what was suggested in it is rejected, and what is
        suggested there later is not told."""
        mark = self._made(state="right", note=note, box=list(box), on=on, version=version)
        for other in self.marks:
            if other.state in ("suggested", "held") and mark.meets(other):
                other.state, other.why = "rejected", self._says_right(mark)
        self.marks.append(mark)
        return mark

    def remove(self, number: int) -> None:
        """Take out a mark that was made by mistake, as if it never was. One a finder suggested is
        judged instead, so that it counts: :meth:`reject` it.

        Raises:
            ValueError: A finder suggested it.
        """
        mark = self.get(number)
        if mark.found:
            raise ValueError(f"Mark {number} was suggested by {', '.join(mark.found)}: reject it, and say why.")
        self.marks.remove(mark)

    # -- suggestions ------------------------------------------------------
    @property
    def record(self) -> IssueRecord:
        """How often each finder's suggestions were right, in this review and :attr:`others`."""
        return IssueRecord([*self.others, self])

    def trust(self) -> List[IssueTrust]:
        """How often each kind of suggestion was right in this review alone."""
        return IssueRecord([self]).trusts

    def suggest(self, found: Iterable[Union[Issue, IssueMark]], finder: str, version: str = "") -> List[IssueMark]:
        """Take what a finder says, and return what of it is news: a place nobody marked, of a kind
        that has not mostly proved wrong. The rest is kept count of; what was held back is in
        :attr:`marks` with the state ``held``.

        Parameters:
            found: The issues of any check of ours, or marks a finder made.
            finder: Its name. A finder that was changed takes a new one: its record starts afresh.
            version: The version it looked at.
        """
        self._named(version)
        marks = [IssueMark.of(one) for one in found]
        for mark in marks:
            if "." not in mark.kind:  # with a dot it is a check's own code
                self._known(mark.kind)
            IssueMark.validate(mark.to_dict()).raise_if_errors(f"{finder}: ")
        held, news = self.record.held(finder), []
        for new in marks:
            known = self._covering(new, version)
            if known is not None and known.state != "right":
                known.found[finder] = sorted({*known.found.get(finder, ()), new.kind})
                continue
            if new.kind not in self.kinds:
                self.own_kinds[new.kind] = f"as {finder} reports it"
            mark = self._made(
                kind=new.kind,
                state="rejected" if known else "held" if new.kind in held else "suggested",
                note=new.note,
                severity=new.severity,
                box=new.box,
                on=new.on,
                version=version,
                why=self._says_right(known) if known else "",
                found={finder: [new.kind]},
            )
            self.marks.append(mark)
            if mark.state == "suggested":
                news.append(mark)
        run = {"finder": finder, "version": version}
        if run not in self.runs:
            self.runs.append(run)
        return news

    def confirm(self, number: int, kind: Optional[str] = None, note: Optional[str] = None) -> IssueMark:
        """It is a fault: of *kind*, where it was suggested as another."""
        kind = self._known(kind) if kind else None
        mark = self._turn(number, "open", "suggested", "held", "rejected")
        mark.kind, mark.note, mark.why = kind or mark.kind, note or mark.note, ""
        return mark

    def reject(self, number: int, why: str) -> IssueMark:
        """It is no fault, and why. An agent takes a mark of its own back the same way."""
        mark = self._turn(number, "rejected", "suggested", "held", "open", "back")
        mark.why = why
        return mark

    # -- later versions ---------------------------------------------------
    def close(self, number: int, version: str = "") -> IssueMark:
        """It is fixed, as *version* shows."""
        self._named(version)
        mark = self._turn(number, "fixed", "open", "back")
        mark.seen.append({"version": version, "there": False})
        return mark

    def reopen(self, number: int, version: str = "") -> IssueMark:
        """It was closed too soon, or came back in *version*."""
        self._named(version)
        mark = self._turn(number, "back", "fixed")
        mark.seen.append({"version": version, "there": True})
        return mark

    def recheck(self, version: str, look: Callable[[IssueMark], Optional[bool]]) -> List[Tuple[IssueMark, Optional[bool]]]:
        """Look at every fault again in a new version. One that was fixed and is there again comes
        back; none is closed, which is for :meth:`close`, by who has looked.

        Parameters:
            look: Given a mark, whether the fault is still there; ``None`` where that cannot be told.

        Returns:
            Each fault, and what *look* said of it.
        """
        self._named(version)
        looked = [(mark, look(mark)) for mark in self.marks if mark.fault]
        for mark, there in looked:
            if there is None:
                continue
            mark.seen.append({"version": version, "there": bool(there)})
            if there and mark.state == "fixed":
                mark.state = "back"
        return looked

    # -- cost -------------------------------------------------------------
    def log_work(self, version: str, minutes: float, tokens: int = 0, note: str = "") -> None:
        """Keep what a version took to make, so that a way of working is known by its cost too.

        Parameters:
            version: The version it made.
            minutes: How long it took.
            tokens: About how many tokens the agents used; 0 where a person or a script made it.
            note: What was done.
        """
        self._named(version)
        if not (0 <= minutes < math.inf and 0 <= tokens < math.inf):
            raise ValueError(f"Work takes some minutes and some tokens, not {minutes!r} and {tokens!r}.")
        done = {"version": version, "minutes": round(float(minutes), 1), "tokens": int(tokens)}
        self.work.append({**done, "note": note} if note else done)

    def took(self, version: Optional[str] = None) -> Tuple[float, int]:
        """The minutes and the tokens that went into *version*, or into them all."""
        done = [entry for entry in self.work if version in (None, entry["version"])]
        return round(sum(entry["minutes"] for entry in done), 1), sum(entry["tokens"] for entry in done)

    # -- telling ----------------------------------------------------------
    @property
    def rebuild(self) -> List[IssueMark]:
        """The open faults no size, place or edge puts right (:attr:`IssueMark.REBUILD`). While there
        is one, what it marks is built another way before any size is tuned."""
        return [mark for mark in self.marks if mark.state in ("open", "back") and mark.kind in IssueMark.REBUILD]

    @property
    def issues(self) -> List[Issue]:
        """The faults that are open, those to :attr:`rebuild` first. Its codes are ``review.<kind>``,
        or the code of the check that reports that kind."""
        rebuild = self.rebuild
        rest = [mark for mark in self.marks if mark.state in ("open", "back") and mark not in rebuild]
        return [
            Issue(
                code=mark.kind if "." in mark.kind else f"review.{mark.kind}",
                message=mark.note or self.kinds[mark.kind],
                severity=mark.severity,
                location=f"{self.subject} {mark.place}".strip(),
            )
            for mark in rebuild + rest
        ]

    def picture(
        self,
        source: Any,
        result: Any,
        *,
        on: str = "",
        states: Sequence[str] = ("open", "back"),
        crop: Optional[Sequence[int]] = None,
        scale: float = 1.0,
    ) -> "Image.Image":
        """The source and the result side by side, the same number at the same place in both, and what
        each number says under them.

        Parameters:
            source, result: Two pictures of one size: paths, images or arrays (rows, columns, RGB; whole
                numbers to 255 or fractions of 1).
            on: Only the marks of this picture, and those that name none.
            states: Only the marks in these states.
            crop: Only this part of the pictures, ``(left, top, right, bottom)``.
            scale: How many times larger.
        """
        from PIL import Image, ImageDraw, ImageFont

        sides = [self._pictured(side) for side in (source, result)]
        if sides[0].size != sides[1].size:
            raise ValueError(f"The two pictures are of one size, not {sides[0].size} and {sides[1].size}.")
        left, top, right, bottom = crop or (0, 0, *sides[0].size)
        wide, high = max(1, round((right - left) * scale)), max(1, round((bottom - top) * scale))
        shown = [
            mark
            for mark in self.marks
            if mark.state in states and len(mark.box) == 4 and not (on and mark.on and mark.on != on)
            and mark.box[0] < right and mark.box[2] > left and mark.box[1] < bottom and mark.box[3] > top
        ]
        font = ImageFont.load_default()
        step, gap = 16, 4
        lines = []
        for mark in shown:
            says = f"{mark.id}  {mark.kind or 'right'}: {mark.note or self.kinds.get(mark.kind, '')}"
            line = ""
            for word in says.split():
                longer = f"{line} {word}" if line else word
                if line and font.getlength(longer) > 2 * wide - gap:
                    lines.append(line)
                    longer = f"    {word}"
                line = longer
            lines.append(line)
        sheet = Image.new("RGB", (2 * wide + gap, high + (step * len(lines) + 2 * gap if lines else 0)), (30, 30, 30))
        for index, side in enumerate(sides):
            side = side.crop((left, top, right, bottom)).resize((wide, high), Image.LANCZOS)
            draw = ImageDraw.Draw(side)
            for mark in shown:
                x0, y0, x1, y1 = (round((v - o) * scale) for v, o in zip(mark.box, (left, top, left, top)))
                draw.rectangle((x0, y0, x1, y1), outline=self.INK)
                label = str(mark.id)
                room = (wide - font.getlength(label) - 6, high - step)  # inside the part that is shown
                at = tuple(max(0, min(v, most)) + pad for v, most, pad in zip((x0, y0), room, (3, 2)))
                box = draw.textbbox(at, label, font=font)
                draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=(0, 0, 0))
                draw.text(at, label, font=font, fill=self.INK)
            sheet.paste(side, (index * (wide + gap), 0))
        draw = ImageDraw.Draw(sheet)
        for index, line in enumerate(lines):
            draw.text((gap, high + gap + index * step), line, font=font, fill=self.INK)
        return sheet
