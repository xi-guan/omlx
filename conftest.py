# SPDX-License-Identifier: Apache-2.0


def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        return
    for plugin in config.pluginmanager.get_plugins():
        if type(plugin).__name__ == "WorkerInteractor":
            vars(type(plugin))["__init__"].__globals__["setproctitle"] = lambda _: None
