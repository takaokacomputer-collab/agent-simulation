import unittest

from rumor_sim.metrics import calculate_metrics
from rumor_sim.model import SimulationConfig, run_simulation
from rumor_sim.network import NetworkConfig, generate_network


class SimulationTests(unittest.TestCase):
    def test_same_seed_is_reproducible(self):
        network_config = NetworkConfig(kind="random", n_agents=50, seed=7)
        network_a = generate_network(network_config)
        network_b = generate_network(network_config)
        config = SimulationConfig(
            n_agents=50,
            initial_spreaders=3,
            infection_probability=0.2,
            stop_probability=0.1,
            max_steps=50,
            seed=7,
        )

        result_a = run_simulation(config, network_a)
        result_b = run_simulation(config, network_b)

        self.assertEqual(result_a.states_by_step, result_b.states_by_step)
        self.assertTrue(result_a.history.equals(result_b.history))

    def test_population_is_conserved(self):
        network = generate_network(NetworkConfig(kind="small_world", n_agents=80, seed=11))
        config = SimulationConfig(
            n_agents=80,
            initial_spreaders=4,
            infection_probability=0.35,
            stop_probability=0.2,
            max_steps=60,
            seed=11,
        )

        result = run_simulation(config, network)

        totals = result.history["susceptible"] + result.history["spreading"] + result.history["stopped"]
        self.assertTrue((totals == 80).all())

    def test_no_infection_boundary(self):
        network = generate_network(NetworkConfig(kind="scale_free", n_agents=40, seed=3))
        config = SimulationConfig(
            n_agents=40,
            initial_spreaders=5,
            infection_probability=0.0,
            stop_probability=1.0,
            max_steps=10,
            seed=3,
        )

        result = run_simulation(config, network)
        metrics = calculate_metrics(result.history)

        self.assertEqual(metrics.final_reached, 5)
        self.assertEqual(metrics.duration_steps, 1)
        self.assertEqual(int(result.history.iloc[-1]["spreading"]), 0)

    def test_network_generators_create_expected_size(self):
        for kind in ["random", "small_world", "scale_free"]:
            with self.subTest(kind=kind):
                network = generate_network(NetworkConfig(kind=kind, n_agents=30, seed=19))
                self.assertEqual(len(network.adjacency), 30)
                self.assertEqual(len(network.positions), 30)
                self.assertGreater(len(network.edges), 0)


if __name__ == "__main__":
    unittest.main()
