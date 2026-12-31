# !/usr/bin/python
# coding=utf-8
"""The folders a batch writes to, one for each folder of images it reads."""

import logging
import os
import shutil
from pathlib import Path
from typing import List, Sequence

# From this package:
from pythontk.file_utils._file_utils import FileUtils
from pythontk.img_utils._img_utils import ImgUtils

logger = logging.getLogger(__name__)


class _OutputDirs:
    """What :class:`ExposureEqualizer` and :class:`ImageCurator` write to: never
    emptied where that would delete an image still to be read."""

    @staticmethod
    def of(source_dirs: Sequence[str], output_root: str, suffix: str) -> List[str]:
        """``<output_root>/<stem><suffix>`` for each source, in order
        (:meth:`ImgUtils.unique_dir_stems`).

        Raises:
            ValueError: One is another source of the batch, whose images it
                would replace before they are read.
        """
        stems = ImgUtils.unique_dir_stems(source_dirs)
        out_dirs = [os.path.join(output_root, stem + suffix) for stem in stems]
        for source, out_dir in zip(source_dirs, out_dirs):
            for other in source_dirs:
                if FileUtils.is_same_file(out_dir, other) and not FileUtils.is_same_file(source, other):
                    raise ValueError(
                        f"What is made of {source} would go to {out_dir}, which is read too: "
                        f"choose another output folder or suffix."
                    )
        return out_dirs

    @staticmethod
    def clear(out_dir: str, source_dirs: Sequence[str]) -> None:
        """Delete what an earlier run left in *out_dir*; one that is a source,
        or holds one, stays as it is, and is said."""
        if not os.path.isdir(out_dir):
            return
        for source in source_dirs:
            path = Path(os.path.abspath(source))
            if any(FileUtils.is_same_file(out_dir, str(p)) for p in (path, *path.parents)):
                logger.warning(
                    f"{out_dir} holds the images of {source}: written over, not emptied, "
                    f"so an earlier run's files stay."
                )
                return
        shutil.rmtree(out_dir, ignore_errors=True)
