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
