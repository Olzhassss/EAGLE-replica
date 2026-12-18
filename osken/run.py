"""Run one EAGLE controller selected by EAGLE_NETWORK and EAGLE_CONTROLLER_ID."""

import logging
import os

from os_ken import cfg
from os_ken.base.app_manager import AppManager

# Registers the --ofp-* options parsed below.
from os_ken.controller import controller  # noqa: F401

from osken.network import load_network


def main() -> None:
    """Bind OpenFlow to the configured controller endpoint and serve until stopped."""
    logging.basicConfig(level=logging.INFO)
    network = load_network(os.environ["EAGLE_NETWORK"])
    row = network.controllers[os.environ["EAGLE_CONTROLLER_ID"]]
    cfg.CONF(
        args=[
            "--ofp-listen-host",
            row.get("listen_host", row["host"]),
            "--ofp-tcp-listen-port",
            str(row["openflow_port"]),
        ],
        project="os_ken",
        default_config_files=[],
    )
    AppManager.run_apps(["osken.eagle_controller"])


if __name__ == "__main__":
    main()
