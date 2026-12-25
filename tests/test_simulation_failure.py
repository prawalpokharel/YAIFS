"""Regression tests for a failure inside the simulation thread (issue #3).

A registered process that raises stops ``yafs-simulation-thread``. Before
this fix, ``Simulation.run()`` and ``SimulationService.wait_until_ready()``
kept waiting for a scheduled time that the dead thread never reached, and a
later ``run()`` started a new thread that continued without the failed
process.

The scenario under test is ``tutorial_scenarios/using_API_layer``, the one
used in the issue. Every blocking call goes through ``_call_with_deadline``,
so a regression fails the test and does not hang the suite.
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from yafs.api import Infrastructure, Simulation
from yafs.distribution import deterministicDistributionStartPoint
from yafs.services.models import SimulationStatus
from yafs.services.simulation_service import SimulationService

SCENARIO = (
    Path(__file__).resolve().parents[1] / "tutorial_scenarios" / "using_API_layer"
)
SEED = 1
FAILURE_TIME = 50
STOP_TIME = 500
DEADLINE = 30.0
EXISTING_NODE = "edc-0-worker-1"
MISSING_NODE = "no-such-node"


def _create_user_on(node_id):
    def callback(context):
        context.create_user(
            app_ref=0,
            message="M.AR.0_0",
            node_id=node_id,
            lambda_value=10,
        )

    return callback


def _divide_by_zero(context):
    return 1 / 0


def _count_activation(context):
    return None


def _from_failure_time():
    return deterministicDistributionStartPoint(FAILURE_TIME, 1000, name="probe")


def _call_with_deadline(testcase, function, *args, **kwargs):
    """Run a blocking call in a helper thread and fail if it does not return."""
    outcome = {}

    def target():
        try:
            outcome["value"] = function(*args, **kwargs)
        except Exception as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(DEADLINE)
    if worker.is_alive():
        testcase.fail(f"{function.__qualname__} did not return within {DEADLINE:g} s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _wait_for_failed_state(testcase, simulation):
    deadline = time.monotonic() + DEADLINE
    while time.monotonic() < deadline:
        state = simulation.get_state()
        if state.get("failed"):
            return state
        time.sleep(0.01)
    testcase.fail(f"get_state() did not report the failure within {DEADLINE:g} s")


def _activations(simulation, name):
    for row in simulation.list_processes():
        if row["name"] == name:
            return row["activation_count"]
    raise KeyError(name)


class SimulationFailureTest(unittest.TestCase):
    def setUp(self):
        results = tempfile.TemporaryDirectory()
        self.addCleanup(results.cleanup)
        infrastructure = Infrastructure(
            path_to_lab_scenario=SCENARIO,
            results_path=results.name + "/",
        )
        self.sim = Simulation(infrastructure=infrastructure, seed=SEED)
        self.addCleanup(self.sim.stop)

    def test_run_raises_the_exception_of_a_registered_process(self):
        self.sim.register_process(
            "boom", _create_user_on(MISSING_NODE), _from_failure_time()
        )

        with self.assertRaises(ValueError) as raised:
            _call_with_deadline(self, self.sim.run, stop_time=STOP_TIME, step=100)

        self.assertIn(MISSING_NODE, str(raised.exception))
        self.assertIn(
            f"simulation time {FAILURE_TIME}", " ".join(raised.exception.__notes__)
        )
        state = self.sim.get_state()
        self.assertEqual(state["now"], FAILURE_TIME)
        self.assertTrue(state["failed"])
        self.assertEqual(
            state["error"],
            f"ValueError: Node does not exist in the simulation: {MISSING_NODE}",
        )

    def test_run_raises_a_second_exception_type(self):
        self.sim.register_process("divide", _divide_by_zero, _from_failure_time())

        with self.assertRaises(ZeroDivisionError):
            _call_with_deadline(self, self.sim.run, stop_time=STOP_TIME, step=100)

        state = self.sim.get_state()
        self.assertEqual(state["now"], FAILURE_TIME)
        self.assertEqual(state["error"], "ZeroDivisionError: division by zero")

    def test_failure_after_run_for_returns_is_reported_and_not_resumed(self):
        self.sim.register_process(
            "boom", _create_user_on(MISSING_NODE), _from_failure_time()
        )
        self.sim.register_process(
            "counter",
            _count_activation,
            deterministicDistributionStartPoint(0, 10, name="counter"),
        )

        first = self.sim.run_for(STOP_TIME, step=100)
        self.assertEqual(first["now"], 0.0)
        self.assertFalse(first["failed"])

        state = _wait_for_failed_state(self, self.sim)
        self.assertEqual(state["now"], FAILURE_TIME)
        self.assertTrue(state["error"].startswith("ValueError: "))
        self.assertFalse(self.sim.is_running())
        counted = _activations(self.sim, "counter")

        with self.assertRaises(ValueError):
            self.sim.run_for(100)
        with self.assertRaises(ValueError):
            _call_with_deadline(self, self.sim.run, stop_time=STOP_TIME + 100, step=100)

        self.assertEqual(self.sim.get_state()["now"], FAILURE_TIME)
        self.assertEqual(_activations(self.sim, "counter"), counted)

    def test_healthy_runs_pause_resume_and_schedule_another_window(self):
        self.sim.register_process(
            "create", _create_user_on(EXISTING_NODE), _from_failure_time()
        )

        self.sim.run_for(300, step=1)
        self.sim.pause()
        self.assertTrue(self.sim.get_state()["paused"])
        self.sim.resume()
        first = _call_with_deadline(self, self.sim.run, stop_time=300, step=10)
        second = _call_with_deadline(self, self.sim.run, stop_time=600, step=100)

        self.assertEqual(first["now"], 300)
        self.assertEqual(second["now"], 600)
        self.assertFalse(second["failed"])
        self.assertIsNone(second["error"])
        self.assertEqual(_activations(self.sim, "create"), 1)


class SimulationServiceFailureTest(unittest.TestCase):
    def setUp(self):
        results = tempfile.TemporaryDirectory()
        self.addCleanup(results.cleanup)
        self.service = SimulationService(default_results_root=results.name + "/")
        state = self.service.create_simulation(scenario_path=SCENARIO, seed=SEED)
        self.simulation_id = state.summary.id
        self.addCleanup(self.service.stop, self.simulation_id)

    def _add_node_failure(self, node_id):
        self.service.create_process(
            self.simulation_id,
            {
                "name": "node-failure",
                "kind": "node_failure",
                "activation": {
                    "kind": "deterministic_with_start",
                    "start": FAILURE_TIME,
                    "time": 1000,
                },
                "params": {"node_id": node_id},
            },
        )

    def _schedule_and_wait(self, duration):
        self.service.schedule_for(self.simulation_id, duration=duration, step=100)
        return _call_with_deadline(
            self,
            self.service.wait_until_ready,
            self.simulation_id,
            poll_interval=0.01,
        )

    def test_wait_until_ready_returns_the_failed_state_with_its_error(self):
        self._add_node_failure(MISSING_NODE)

        state = self._schedule_and_wait(STOP_TIME)

        self.assertEqual(state.summary.status, SimulationStatus.FAILED)
        self.assertEqual(state.summary.now, FAILURE_TIME)
        self.assertEqual(
            state.summary.error,
            f"ValueError: Node does not exist in the simulation: {MISSING_NODE}",
        )
        with self.assertRaises(RuntimeError):
            self.service.schedule_for(self.simulation_id, duration=100)

    def test_wait_until_ready_reports_a_second_exception_type(self):
        simulation = self.service.registry.require(self.simulation_id).simulation
        simulation.register_process("divide", _divide_by_zero, _from_failure_time())

        state = self._schedule_and_wait(STOP_TIME)

        self.assertEqual(state.summary.status, SimulationStatus.FAILED)
        self.assertEqual(state.summary.error, "ZeroDivisionError: division by zero")

    def test_healthy_windows_become_idle(self):
        self._add_node_failure(EXISTING_NODE)

        first = self._schedule_and_wait(STOP_TIME)
        second = self._schedule_and_wait(100)

        self.assertEqual(first.summary.status, SimulationStatus.IDLE)
        self.assertEqual(first.summary.now, STOP_TIME)
        self.assertEqual(second.summary.status, SimulationStatus.IDLE)
        self.assertEqual(second.summary.now, STOP_TIME + 100)
        self.assertIsNone(second.summary.error)


if __name__ == "__main__":
    unittest.main()
