# 🤖 Agentic AI — From Foundations to Intelligent Agents

<p align="center">
  <strong>A hands-on journey into Generative AI, LLM workflows, LangChain, LangGraph, and intelligent AI agents.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white" alt="LangChain"/>
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=graphql&logoColor=white" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logo=groq&logoColor=white" alt="Groq"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
</p>

<p align="center">
  <a href="https://github.com/Coderamrish/Agentic-AI">Repository</a> •
  <a href="#-learning-roadmap">Learning Roadmap</a> •
  <a href="#-getting-started">Getting Started</a>
</p>

---

## 📌 About This Repository

Welcome to **Agentic AI** — my hands-on learning journey into Generative AI and autonomous AI systems.

This repository explores how to move beyond basic LLM interactions and build intelligent applications capable of following structured workflows, maintaining state, interacting with tools, and executing multi-step tasks.

The focus is on practical implementation rather than theory alone. Each notebook introduces concepts through experiments, code implementations, and progressively more advanced workflows.

### 🎯 Key Learning Areas

- Large Language Models (LLMs) and prompt engineering.
- LangChain and LLM application development.
- Sequential and conditional workflow orchestration.
- LangGraph state management and graph-based execution.
- Conversation memory and persistence.
- Tool calling and external tool integration.
- Model integration using OpenAI and Groq.
- Model Context Protocol (MCP) and MCP clients.
- Building intelligent, tool-using AI agents.

---

## 🗺️ Learning Roadmap

The repository follows a progressive, hands-on learning path.

### 1. Foundations & LLM Workflows

| # | Notebook | Concepts Covered |
|---|---|---|
| 00 | `0_test_installation.ipynb` | Environment setup and dependency verification |
| 01 | `1_bmi_workflow.ipynb` | Introduction to workflow design |
| 02 | `2_simple_llm_workflow.ipynb` | Basic LLM integration and execution |
| 03 | `3_prompt_chaining.ipynb` | Sequential prompt chaining |
| 04 | `4_batsman_workflow.ipynb` | Structured, multi-step workflow implementation |
| 05 | `5_UPSC_essay_workflow.ipynb` | Essay generation workflow |
| 06 | `6_quadratic_equation_workflow.ipynb` | Problem-solving workflow |
| 07 | `7_review_reply_workflow.ipynb` | Review analysis and response generation |
| 08 | `8_X_post_generator.ipynb` | AI-powered social media content generation |

### 2. LangGraph & Conversational AI

| # | File | Concepts Covered |
|---|---|---|
| 09 | `9_basic_chatbot.ipynb` | Building a conversational chatbot using LangGraph |
| 10 | `10_persistence.ipynb` | Graph persistence, checkpoints, and conversational state |
| 11 | `11_tools.ipynb` | Tool calling, tool execution, and agent-tool interaction |
| 12 | `12_mcp.py` | MCP client integration with LangGraph and external MCP tools |

### 🔜 Exploring Next

The learning journey will continue with:

- Advanced LangGraph architectures.
- Human-in-the-loop workflows.
- Multi-agent systems and agent collaboration.
- Retrieval-Augmented Generation (RAG).
- Agent evaluation, observability, and reliability.
- Real-world Agentic AI applications.

*This roadmap evolves as new implementations and experiments are added.*

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM application development and integrations |
| LangGraph | Stateful workflows and agent orchestration |
| OpenAI | LLM integration |
| Groq | Fast LLM inference |
| MCP | Standardized integration with external tools and services |
| Jupyter Notebook | Interactive development and experimentation |
| Python-dotenv | Environment variable management |

---

## 🚀 Getting Started

Follow these steps to explore and run the implementations locally.

### 1. Clone the repository

```bash
git clone https://github.com/Coderamrish/Agentic-AI.git
cd Agentic-AI
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv myenv
myenv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv myenv
source myenv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add the API keys required by the implementations you want to run.

```env
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
```

You only need the credentials for the provider used by a particular implementation.

**Important:** Never commit your `.env` file or expose API credentials publicly.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks and execute the cells in sequence.

### 6. Run the MCP implementation

The MCP example is a Python script rather than a notebook.

```bash
python 12_mcp.py
```

Make sure the configured MCP servers are accessible and their connection settings are correct before running it.

---

## 📁 Repository Structure

```text
Agentic-AI/
│
├── 0_test_installation.ipynb
│
├── 1_bmi_workflow.ipynb
├── 2_simple_llm_workflow.ipynb
├── 3_prompt_chaining.ipynb
├── 4_batsman_workflow.ipynb
├── 5_UPSC_essay_workflow.ipynb
├── 6_quadratic_equation_workflow.ipynb
├── 7_review_reply_workflow.ipynb
├── 8_X_post_generator.ipynb
│
├── 9_basic_chatbot.ipynb
├── 10_persistence.ipynb
├── 11_tools.ipynb
├── 12_mcp.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔐 Environment & Security

- API credentials are managed through environment variables.
- `.env` files should remain excluded through `.gitignore`.
- Virtual environments are not committed to the repository.
- Dependencies are documented in `requirements.txt`.
- External MCP servers may require separate configuration and access.

---

## 📈 Project Progress

This repository is an evolving collection of hands-on implementations documenting my journey from foundational LLM workflows to more advanced agentic architectures.

The emphasis is on understanding the underlying concepts, implementing them in Python, experimenting with different frameworks, and progressively developing the skills required to build intelligent AI applications.

New notebooks, experiments, and implementations will continue to be added.

---

## 👨‍💻 Author

**Amrish Kumar Tiwary**

- GitHub: [@Coderamrish](https://github.com/Coderamrish)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/amrish-kumar-tiwary-171776278/)

---

<p align="center">
  ⭐ If you find this repository useful, consider giving it a star!
</p>

<p align="center">
  <i>Learn. Build. Experiment. Evolve. 🚀</i>
</p>
