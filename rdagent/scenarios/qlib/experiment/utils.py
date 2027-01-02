import re
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from jinja2 import Environment, StrictUndefined

from rdagent.components.coder.factor_coder.config import FACTOR_COSTEER_SETTINGS
from rdagent.utils.env import QlibCondaConf, QlibCondaEnv


def generate_data_folder_from_qlib(*, destinations=None):
    from rdagent.components.coder.factor_coder.factor import bundle_lock, factor_source_dir
    from rdagent.scenarios.qlib.experiment.factor_data_template.generate import (
        MARGIN_LAG, OPTIONAL_PANELS, PANELS, provider_dir, snapshot,
    )

    template = Path(__file__).parent / "factor_data_template"
    root = provider_dir()
    destinations = destinations or [factor_source_dir(mode) for mode in ("All", "Debug")]
    full, debug = destinations
    if (full.resolve().is_relative_to(debug.resolve()) or debug.resolve().is_relative_to(full.resolve())
            or any(p.is_symlink() or root.is_relative_to(p.resolve()) or p.resolve().is_relative_to(root)
                   for p in destinations)):
        raise ValueError("Expected separate factor source directories")
    qlib_env = QlibCondaEnv(conf=QlibCondaConf())
    qlib_env.prepare()
    with ExitStack() as stack:
        for dest in destinations:
            dest.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(stack.enter_context(TemporaryDirectory(dir=full.parent)))
        shutil.copy2(template / "generate.py", stage)
        result = qlib_env.run(local_path=str(stage), entry="python generate.py",
                              env={"QLIB_DATA_DIR": str(root), "QLIB_OUTPUT_DIR": str(stage)})
        if result.exit_code != 0:
            raise RuntimeError(f"QLib source generation exited with {result.exit_code}: {result.stdout}")
        with snapshot(root) as snaps:
            tier = snaps["tier1"]
            margin = snaps["margin"]
            moneyflow = snaps["moneyflow"]
            fundamental = snaps["fundamental"]
            expected = ["daily_pv", *PANELS] if tier else ["daily_pv"]
            for key, (panel_name, _) in OPTIONAL_PANELS.items():
                if snaps[key]:
                    expected.append(panel_name)
            prepared = []
            for mode, dest in zip(("all", "debug"), destinations):
                temp = Path(stack.enter_context(TemporaryDirectory(dir=dest.parent)))
                new = temp / "new"
                new.mkdir()
                for name in expected:
                    path = stage / f"{name}_{mode}.h5"
                    if not path.is_file():
                        raise RuntimeError(f"Missing generated {path.name}")
                    with pd.HDFStore(path, mode="r") as store:
                        storer = store.get_storer("data")
                        attrs = storer.attrs
                        if getattr(attrs, "qlib_provider", str(root)) != str(root):
                            raise RuntimeError(f"Wrong QLib provider for {path.name}")
                        if getattr(attrs, "tier1_generation", None) != (tier[0]["generation"] if tier else None):
                            raise RuntimeError(f"Tier 1 generation changed while building {path.name}")
                        if getattr(attrs, "margin_generation", None) != (margin["generation"] if margin else None):
                            raise RuntimeError(f"Margin generation changed while building {path.name}")
                        if margin and getattr(attrs, "margin_disclosure_lag", None) != MARGIN_LAG:
                            raise RuntimeError(f"Invalid margin disclosure lag in {path.name}")
                        if getattr(attrs, "moneyflow_generation", None) != (moneyflow["generation"] if moneyflow else None):
                            raise RuntimeError(f"Moneyflow generation changed while building {path.name}")
                        if getattr(attrs, "fundamental_generation", None) != (fundamental["generation"] if fundamental else None):
                            raise RuntimeError(f"Fundamental generation changed while building {path.name}")
                    shutil.move(path, new / f"{name}.h5")
                shutil.copy2(template / "README.md", new)
                prepared.append((dest, new, temp / "old"))

            with bundle_lock(*destinations, publish=True):
                swapped = []
                try:
                    for dest, new, old in prepared:
                        if dest.exists():
                            dest.rename(old)
                        swapped.append((dest, new, old))
                        new.rename(dest)
                except BaseException:
                    for dest, new, old in reversed(swapped):
                        if dest.exists():
                            dest.rename(new)
                        if old.exists():
                            old.rename(dest)
                    raise


def _description_frame(path):
    # A partial fixed-HDF read can truncate MultiIndex levels independently of
    # their codes. Read just the block schema for the daily source panels.
    if path.name in {
        "daily_pv.h5", "daily_basic.h5", "daily_industry.h5",
        "daily_margin.h5", "daily_moneyflow.h5", "daily_fundamental.h5",
    }:
        with pd.HDFStore(path, mode="r") as store:
            storer = store.get_storer("data")
            if not storer.is_table and storer.attrs.axis1_variety == "multi":
                names = [getattr(storer.group, f"axis1_level{i}")._v_attrs.name
                         for i in range(storer.attrs.axis1_nlevels)]
                fields = {}
                for i in range(storer.attrs.nblocks):
                    block = getattr(storer.group, f"block{i}_values")
                    dtype = getattr(block._v_attrs, "value_type", None) or getattr(block, "dtype", object)
                    for col in storer.read_index(f"block{i}_items"):
                        fields[col] = pd.Series(dtype=dtype)
                index = pd.MultiIndex.from_tuples([], names=names)
                return pd.DataFrame(fields, index=index, columns=storer.read_index("axis0"))
    return pd.read_hdf(path)


def get_file_desc(p: Path, variable_list=[]) -> str:
    """
    Get the description of a file based on its type.

    Parameters
    ----------
    p : Path
        The path of the file.

    Returns
    -------
    str
        The description of the file.
    """
    p = Path(p)

    JJ_TPL = Environment(undefined=StrictUndefined).from_string(
        """
# {{file_name}}

## File Type
{{type_desc}}

## Content Overview
{{content}}
"""
    )

    if p.name.endswith(".h5"):
        df = _description_frame(p)

        df_info = "### Data Structure\n"
        df_info += (
            f"- Index: MultiIndex with levels {df.index.names}\n"
            if isinstance(df.index, pd.MultiIndex)
            else f"- Index: {df.index.name}\n"
        )

        df_info += "\n### Columns\n"
        columns = df.dtypes.to_dict()
        grouped_columns = {}

        for col in columns:
            if col.startswith("$"):
                prefix = col.split("_")[0] if "_" in col else col
                grouped_columns.setdefault(prefix, []).append(col)
            else:
                grouped_columns.setdefault("other", []).append(col)

        if variable_list:
            df_info += "#### Relevant Columns:\n"
            relevant_line = ", ".join(f"{col}: {columns[col]}" for col in variable_list if col in columns)
            df_info += relevant_line + "\n"
        else:
            df_info += "#### All Columns:\n"
            grouped_items = list(grouped_columns.items())
            for prefix, cols in grouped_items:
                header = "Other Columns" if prefix == "other" else f"{prefix} Related Columns"
                df_info += f"\n#### {header}:\n"
                line = ", ".join(f"{col}: {columns[col]}" for col in cols)
                df_info += line + "\n"

        if "REPORT_PERIOD" in df.columns:
            one_instrument = df.index.get_level_values("instrument")[0]
            df_on_one_instrument = df.loc[pd.IndexSlice[:, one_instrument], ["REPORT_PERIOD"]]
            df_info += "\n### Sample Data\n"
            df_info += f"Showing data for instrument {one_instrument}:\n"
            df_info += str(df_on_one_instrument.head(5))

        return JJ_TPL.render(
            file_name=p.name,
            type_desc="HDF5 Data File",
            content=df_info,
        )

    elif p.name.endswith(".md"):
        with open(p) as f:
            content = f.read()
            return JJ_TPL.render(
                file_name=p.name,
                type_desc="Markdown Documentation",
                content=content,
            )

    else:
        raise NotImplementedError(
            f"file type {p.name} is not supported. Please implement its description function.",
        )


def get_data_folder_intro(fname_reg: str = ".*", flags=0, variable_mapping=None) -> str:
    """
    Directly get the info of the data folder.
    It is for preparing prompting message.

    Parameters
    ----------
    fname_reg : str
        a regular expression to filter the file name.

    flags: str
        flags for re.match

    Returns
    -------
        str
            The description of the data folder.
    """

    if (
        not Path(FACTOR_COSTEER_SETTINGS.data_folder).exists()
        or not Path(FACTOR_COSTEER_SETTINGS.data_folder_debug).exists()
    ):
        # FIXME: (xiao) I think this is writing in a hard-coded way.
        # get data folder intro does not imply that we are generating the data folder.
        generate_data_folder_from_qlib()
    from rdagent.components.coder.factor_coder.factor import bundle_lock, factor_source_dir

    debug = factor_source_dir("Debug")
    with bundle_lock(debug):
        content_l = [
            get_file_desc(p, (variable_mapping or {}).get(p.stem, []))
            for p in sorted(debug.iterdir()) if re.match(fname_reg, p.name, flags) is not None
        ]
    return "\n----------------- file splitter -------------\n".join(content_l)
