//! Hawkes process model for order arrival simulation
//!
//! This module provides a Hawkes process implementation for simulating
//! self-exciting order arrival patterns in high-frequency trading.

use std::{
    any::Any,
    collections::VecDeque,
};

use rand::Rng;
use rand::rngs::ThreadRng;

use crate::backtest::BacktestError;

/// Configuration parameters for Hawkes process
#[derive(Clone, Debug)]
pub struct HawkesConfig {
    /// Baseline intensity (μ)
    pub baseline_intensity: f64,
    /// Excitation parameter (α)
    pub excitation: f64,
    /// Decay rate (β)
    pub decay_rate: f64,
    /// Maximum intensity to prevent explosion
    pub max_intensity: f64,
    /// Time window for event history (in nanoseconds)
    pub history_window: i64,
}

impl Default for HawkesConfig {
    fn default() -> Self {
        Self {
            baseline_intensity: 10.0,
            excitation: 0.5,
            decay_rate: 1.0,
            max_intensity: 1000.0,
            history_window: 1_000_000_000, // 1 second
        }
    }
}

/// Hawkes process state
#[derive(Clone, Debug)]
pub struct HawkesState {
    /// Current intensity
    pub intensity: f64,
    /// Event history (timestamps in nanoseconds)
    pub event_history: VecDeque<i64>,
    /// Random number generator
    rng: ThreadRng,
    /// Configuration
    config: HawkesConfig,
}

impl HawkesState {
    /// Create a new Hawkes process state
    pub fn new(config: HawkesConfig) -> Self {
        Self {
            intensity: config.baseline_intensity,
            event_history: VecDeque::new(),
            rng: rand::rng(),
            config,
        }
    }

    /// Update intensity based on current time
    pub fn update_intensity(&mut self, current_time: i64) {
        // Remove old events outside the history window
        while let Some(&timestamp) = self.event_history.front() {
            if current_time - timestamp > self.config.history_window {
                self.event_history.pop_front();
            } else {
                break;
            }
        }

        // Calculate intensity: μ + Σ α * exp(-β(t - t_i))
        let mut new_intensity = self.config.baseline_intensity;

        for &event_time in &self.event_history {
            let time_diff = (current_time - event_time) as f64 / 1_000_000_000.0; // Convert to seconds
            if time_diff > 0.0 {
                let contribution = self.config.excitation * (-self.config.decay_rate * time_diff).exp();
                new_intensity += contribution;
            }
        }

        // Apply maximum intensity constraint
        self.intensity = new_intensity.min(self.config.max_intensity);
    }

    /// Record a new event
    pub fn record_event(&mut self, event_time: i64) {
        self.event_history.push_back(event_time);
        self.update_intensity(event_time);
    }

    /// Generate next event time using thinning algorithm
    pub fn next_event_time(&mut self, current_time: i64) -> Result<i64, BacktestError> {
        let mut t = current_time;
        let mut accepted = false;

        while !accepted {
            // Generate candidate time from homogeneous Poisson process
            let u: f64 = self.rng.random();
            let delta_t = -u.ln() / self.config.max_intensity;
            t += (delta_t * 1_000_000_000.0) as i64; // Convert to nanoseconds

            // Update intensity at candidate time
            self.update_intensity(t);

            // Acceptance probability: λ(t) / λ_max
            let accept_prob = self.intensity / self.config.max_intensity;
            let u2: f64 = self.rng.random();

            if u2 <= accept_prob {
                accepted = true;
            }
        }

        Ok(t)
    }

    /// Check if an event should occur in the given time interval
    pub fn should_event_occur(&mut self, start_time: i64, end_time: i64) -> bool {
        // Simple approximation: use average intensity over the interval
        self.update_intensity((start_time + end_time) / 2);
        let prob = self.intensity * ((end_time - start_time) as f64 / 1_000_000_000.0);
        let u: f64 = self.rng.random();
        u < prob
    }

    /// Reset the Hawkes process state
    pub fn reset(&mut self) {
        self.intensity = self.config.baseline_intensity;
        self.event_history.clear();
        self.rng = rand::rng();
    }
}

/// Hawkes process model for order arrival simulation
pub struct HawkesArrivalModel {
    /// Buy side Hawkes process
    buy_process: HawkesState,
    /// Sell side Hawkes process
    sell_process: HawkesState,
    /// Last simulation time
    last_time: i64,
}

impl HawkesArrivalModel {
    /// Create a new Hawkes arrival model
    pub fn new(buy_config: HawkesConfig, sell_config: HawkesConfig) -> Self {
        Self {
            buy_process: HawkesState::new(buy_config),
            sell_process: HawkesState::new(sell_config),
            last_time: 0,
        }
    }

    /// Initialize with current time
    pub fn initialize(&mut self, current_time: i64) {
        self.last_time = current_time;
        self.buy_process.reset();
        self.sell_process.reset();
    }

    /// Simulate order arrivals between two timestamps
    pub fn simulate_arrivals(&mut self, start_time: i64, end_time: i64) -> (Vec<i64>, Vec<i64>) {
        let mut buy_arrivals = Vec::new();
        let mut sell_arrivals = Vec::new();

        let mut current_time = start_time;

        while current_time < end_time {
            // Simulate buy arrivals
            if let Ok(next_buy_time) = self.buy_process.next_event_time(current_time) {
                if next_buy_time < end_time {
                    buy_arrivals.push(next_buy_time);
                    self.buy_process.record_event(next_buy_time);
                    current_time = next_buy_time;
                } else {
                    break;
                }
            }

            // Simulate sell arrivals
            if let Ok(next_sell_time) = self.sell_process.next_event_time(current_time) {
                if next_sell_time < end_time {
                    sell_arrivals.push(next_sell_time);
                    self.sell_process.record_event(next_sell_time);
                    current_time = next_sell_time;
                } else {
                    break;
                }
            }
        }

        (buy_arrivals, sell_arrivals)
    }

    /// Get current intensities
    pub fn get_intensities(&mut self, current_time: i64) -> (f64, f64) {
        self.buy_process.update_intensity(current_time);
        self.sell_process.update_intensity(current_time);
        (self.buy_process.intensity, self.sell_process.intensity)
    }
}

/// Trait for objects that can be cloned as Any
pub trait AnyClone {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl AnyClone for HawkesState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hawkes_basic() {
        let config = HawkesConfig {
            baseline_intensity: 5.0,
            excitation: 0.8,
            decay_rate: 2.0,
            max_intensity: 50.0,
            history_window: 1_000_000_000,
        };

        let mut hawkes = HawkesState::new(config);
        let start_time = 0;

        // Test initial intensity
        hawkes.update_intensity(start_time);
        assert_eq!(hawkes.intensity, 5.0);

        // Record an event and check intensity increase
        hawkes.record_event(start_time);
        assert!(hawkes.intensity > 5.0);
    }

    #[test]
    fn test_hawkes_arrival_model() {
        let buy_config = HawkesConfig::default();
        let sell_config = HawkesConfig::default();

        let mut model = HawkesArrivalModel::new(buy_config, sell_config);
        model.initialize(0);

        let (buy_arrivals, sell_arrivals) = model.simulate_arrivals(0, 100_000_000); // 100ms

        // Should have some arrivals
        assert!(buy_arrivals.len() > 0 || sell_arrivals.len() > 0);

        // Check intensities
        let (buy_intensity, sell_intensity) = model.get_intensities(100_000_000);
        assert!(buy_intensity >= 0.0);
        assert!(sell_intensity >= 0.0);
    }
}