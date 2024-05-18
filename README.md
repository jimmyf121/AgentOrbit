# AgentOrbit

AgentOrbit is a comprehensive framework designed for orchestrating, rigorously testing, and securely executing complex multimodal AI agents. It provides the scaffolding necessary to integrate sophisticated prompt chains, utilize detailed system observations, and establish secure execution pipelines for multi-agent interactions.

## Overview

AgentOrbit abstracts the complexity of building production-grade AI agent systems by providing modular components for agent communication, prompt management, state tracking, and execution monitoring. It focuses on making autonomous operations transparent, traceable, and reliably testable across heterogeneous AI systems.

## Features

*   **Multimodal Agent Orchestration:** Framework for defining and managing complex workflows involving multiple AI agents and data streams.
*   **Prompt Chain Integration:** Tools to seamlessly chain prompts and utilize structured prompt configuration (`promptise_config.py`).
*   **System Observability:** Mechanisms for capturing, tracking, and reporting system observations to ensure rigorous testing and debugging (`agent_observations.py`).
*   **Secure Execution Pipelines:** Architecture supporting secure execution flows for agent tasks, defined through configuration files (`github_release_workflow.yaml`).
*   **Cross-Agent Communication:** Facilitates complex interaction and collaboration between independent AI agents (`cross_agent.py`).
*   **Agent Definition & Interaction:** Modules for core agent functionality, including client interface modules and specialized agent examples (`client_module.py`, `promptise_agent_example.py`).
*   **Utility Integration:** Integrated tools for system context gathering, such as hardware detection, code introspection, and data rendering (`hardware_detection.py`, `code_introspector.py`, `excel_renderer.py`, `xypic_drawer.py`).
*   **Workflow Management:** Configuration-driven pipelines using YAML files for step-by-step orchestration (`navigation_config.yaml`, `github_release_workflow.yaml`).

## Structure

The repository is structured to separate core logic, agent components, system utilities, and testing routines:

*   **`src/core/`**: Contains the fundamental orchestration logic, pipeline execution, and signature processing.
*   **`src/agent/`**: Holds the modules responsible for agent communication, cross-agent coordination, and state observation.
*   **`src/utils/`**: Provides utility functions for interacting with the environment, data manipulation, and introspection.
*   **`tests/`**: Includes integration and unit tests validating the behavior and functionality of the agent components.
*   **`.dockerfile`**: Defines the necessary environment for reproducible execution of the framework.
*   **`yaml`**: Configuration files detailing navigation and execution workflows.

## Setup

### Prerequisites

Ensure you have a working Python environment (e.g., Python 3.8+).

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/jimmyf121/AgentOrbit.git
    cd AgentOrbit
    ```
2.  **Environment Setup (Optional):** While defined by the system, follow the `Dockerfile` instructions for setting up the execution environment.

### Running the Agent System

Agents and pipelines are configured via YAML definitions and execution steps. The core workflow execution can be managed by invoking the specific script:

```bash
python src/regenerate_all.py
```

## Core Concepts

### Agent Philosophy

AgentOrbit is built on the principle of traceable autonomy. Every operation, observation, and decision made by an agent is logged and governed by defined prompt graphs, ensuring that the interaction flow from prompt initiation to final execution is both powerful and fully auditable.

### Pipeline & Hooks

The execution is managed by linking prompt configurations to functional pipeline hooks. System observations collected during execution feed back into core modules to facilitate runtime adjustment and evaluation. The system uses a concept of prompt graphs and hook dependencies to orchestrate complex tasks securely.