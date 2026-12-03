from pathlib import Path
from colorama import Fore, Style, init

import pyfiglet
import sys
import logging
import time
init(autoreset=True)

def setup_node_logger(name: str, node_dir: Path, hierarchical: bool, verbose: bool = False) -> logging.Logger:
    """
    Configures and returns a logger for this node.
    """

    results_dir = node_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / f"node_registry.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s%(message)s",
        datefmt="%H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

def show_banner(task_type: str,
                dataset_name: str,
                variable_target: str | int,
) -> None:
    """
    Prints the start-up banner of the node.
    """
    
    # Generate large ASCII banner
    name_group = "FedDeltaVAR"
    
    try:
        big_text = pyfiglet.figlet_format(name_group, font="slant")
    except Exception:
        big_text = f"\n      {name_group.upper()}      \n"

    # Print banner in bright cyan
    print(Fore.CYAN + Style.BRIGHT + big_text)

    # Subtitle
    print(Fore.MAGENTA + Style.BRIGHT + f"Task: {task_type.capitalize():<12} | Dataset: {dataset_name.capitalize():<12} | Target: {variable_target}")

    # Separator line
    print(Fore.WHITE + "─" * 90)

    # Loading animation
    loading_text = "Initializing      "
    print(Fore.YELLOW + loading_text, end="")
    sys.stdout.flush()

    # Animation loop (10 cycles for smooth feel)
    for _ in range(10):
        for dots in [".  ", ".. ", "...", "   "]:
            sys.stdout.write("\b" * 3 + dots)   # Overwrite only the 3 dot positions
            sys.stdout.flush()
            time.sleep(0.1)

    # Fully clean the line: go back to the start of "Initializing model" and overwrite it
    sys.stdout.write("\r" + " " * (len(loading_text) + 3))  # Clear the entire line
    sys.stdout.write("\r")  # Return cursor to start
    sys.stdout.flush()

    # Print final success message
    print(Fore.GREEN + Style.BRIGHT + "Ready!")

    # Final empty line
    print()