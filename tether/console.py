"""
Screen messages and the log file.

The rule for every program in this library:
    - the SCREEN shows only progress bars and the most important numbers;
    - the LOG FILE (log.txt) gets everything, so details can be checked later.

Example
-------
    log = ConsoleLog("results/van_der_pol/training/2026-12-02_15-01/log.txt")
    log.say("Training started")          # screen AND log file
    log.detail("learning rate 0.002")    # log file only
    log.close()
"""

import time
from pathlib import Path

from tqdm import tqdm

# The repository folder (the folder that holds run.py and tether/). Paths are shown relative to it.
REPOSITORY = Path(__file__).resolve().parents[1]


def short_path(path):
    """
    A path written relative to the repository, for showing on the screen.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    str

    Example
    -------
        short_path("/home/me/tether-library/results/van_der_pol/training/2026-12-02_16-03-53")
        # -> "results/van_der_pol/training/2026-12-02_16-03-53"
    """
    full_path = Path(path).resolve()

    # Step 1: inside the repository -> show the part after the repository folder
    try:
        relative = full_path.relative_to(REPOSITORY)
        return str(relative)
    except ValueError:
        pass

    # Step 2: outside the repository -> show it relative to the folder the command was run from, if possible
    try:
        relative = full_path.relative_to(Path.cwd())
        return str(relative)
    except ValueError:
        return str(path)


def draw_table(headers, rows, left_aligned_columns=None):
    """
    Draw a table with box lines, for the screen.

    Parameters
    ----------
    headers : list of str
        Column titles.
    rows : list of lists of str
        One list per row, one text per column.
    left_aligned_columns : list of int or None
        Column numbers whose text is aligned to the left. All other columns are aligned to the right
        (good for numbers). None = only column 0 is left-aligned.

    Returns
    -------
    list of str   (one string per line)

    Example
    -------
        lines = draw_table(["Horizon", "Error"], [["10", "0.0205"], ["50", "0.0476"]])
        for line in lines:
            print(line)

        ┌─────────┬────────┐
        │ Horizon │  Error │
        ├─────────┼────────┤
        │ 10      │ 0.0205 │
        │ 50      │ 0.0476 │
        └─────────┴────────┘
    """
    if left_aligned_columns is None:
        left_aligned_columns = [0]

    number_of_columns = len(headers)

    # Step 1: the width of each column = its longest text
    widths = []
    for column in range(number_of_columns):
        longest = len(headers[column])
        for row in rows:
            longest = max(longest, len(row[column]))
        widths.append(longest)

    # Step 2: the three kinds of border lines
    top_parts = []
    middle_parts = []
    bottom_parts = []
    for width in widths:
        top_parts.append("─" * (width + 2))
        middle_parts.append("─" * (width + 2))
        bottom_parts.append("─" * (width + 2))
    top_line = "┌" + "┬".join(top_parts) + "┐"
    middle_line = "├" + "┼".join(middle_parts) + "┤"
    bottom_line = "└" + "┴".join(bottom_parts) + "┘"

    # Step 3: one text line from a list of cells
    def text_line(cells, is_header):
        pieces = []
        for column in range(number_of_columns):
            cell = cells[column]
            width = widths[column]
            if is_header or column in left_aligned_columns:
                pieces.append(" " + cell.ljust(width) + " ")
            else:
                pieces.append(" " + cell.rjust(width) + " ")
        return "│" + "│".join(pieces) + "│"

    # Step 4: put it all together
    lines = []
    lines.append(top_line)
    lines.append(text_line(headers, True))
    lines.append(middle_line)
    for row in rows:
        lines.append(text_line(row, False))
    lines.append(bottom_line)

    return lines


class ConsoleLog:
    """
    Writes short messages to the screen and full details to a log file.

    Parameters
    ----------
    log_path : str or Path
        Where the log file is written. The folder is created if it does not exist.

    Example
    -------
        log = ConsoleLog("results/demo/log.txt")
        log.say("Hello")          # shown on screen and saved
        log.detail("Details")     # saved only
        log.close()
    """

    def __init__(self, log_path):
        # Step 1: make sure the folder for the log file exists
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Step 2: open a new, empty log file ("w" = write)
        self.file = open(self.path, "w")

        # Step 3: write a header line with the date and time
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.file.write("=" * 80 + "\n")
        self.file.write(f"Started {now}\n")
        self.file.write("=" * 80 + "\n")
        self.file.flush()

    def say(self, text=""):
        """
        Show a message on the screen AND save it in the log file.

        Parameters
        ----------
        text : str
            The message.
        """
        # tqdm.write prints without breaking a progress bar that is on the screen
        tqdm.write(text)
        self.detail(text)

    def detail(self, text=""):
        """
        Save a message in the log file only (not shown on the screen).

        Parameters
        ----------
        text : str
            The message.
        """
        self.file.write(text + "\n")
        self.file.flush()

    def close(self):
        """Write the finishing time and close the log file."""
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.file.write(f"Finished {now}\n")
        self.file.close()


def progress_bar(total, description, unit):
    """
    Make one tqdm progress bar.

    Parameters
    ----------
    total : int
        How many items the bar counts up to (for example 80 epochs).
    description : str
        Text shown on the left of the bar.
    unit : str
        Name of one item, for example "epoch" or "step".

    Returns
    -------
    tqdm
        The progress bar. Call bar.update(1) after each item and bar.close() at the end.

    Example
    -------
        bar = progress_bar(80, "training", "epoch")
        for epoch in range(80):
            ...
            bar.update(1)
        bar.close()
    """
    bar = tqdm(total=total, desc=description, unit=unit, dynamic_ncols=True, leave=True)
    return bar
