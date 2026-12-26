# 🤖 Agentic AI — From Foundations to Intelligent Agents

<p align="center">
  <strong>A hands-on journey into Agentic AI, LLM workflows, LangChain, and LangGraph.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white" alt="LangChain"/>
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=graphql&logoColor=white" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
</p>

<p align="center">
  <a href="https://github.com/Coderamrish/Agentic-AI">Repository</a> •
  <a href="#-learning-roadmap">Learning Roadmap</a> •
  <a href="#-getting-started">Getting Started</a>
</p>

---

## 📌 About This Repository

Welcome to **Agentic AI** — my practical learning journey into the world of Generative AI and autonomous AI systems.

This repository documents my progress from understanding basic LLM interactions to building structured workflows and intelligent agents.

Instead of focusing only on theory, I am exploring concepts through hands-on Jupyter notebooks, experiments, and implementations.

### 🎯 What I'm Learning

- Understanding Large Language Models (LLMs).
- Building applications using LangChain.
- Designing multi-step LLM workflows.
- Implementing prompt engineering techniques.
- Exploring LangGraph for stateful agent workflows.
- Working with different LLM providers, including OpenAI and Groq.
- Understanding how autonomous AI agents reason and execute tasks.

---

## 🗺️ Learning Roadmap

The repository follows a progressive, notebook-based learning structure.

| # | Notebook | Concepts Covered |
|---|---|---|
| 00 | `0_test_installation.ipynb` | Environment setup and dependency verification |
| 01 | `1_bmi_workflow.ipynb` | Introduction to workflow design |
| 02 | `2_simple_llm_workflow.ipynb` | Building a basic LLM workflow |
| 03 | `3_prompt_chaining.ipynb` | Prompt chaining and sequential execution |

### 🔜 Upcoming Topics

- LangChain fundamentals and LCEL
- LangGraph fundamentals
- State management and graph execution
- Conditional edges and branching workflows
- Tool calling and function execution
- AI agents and multi-agent systems
- Retrieval-Augmented Generation (RAG)
- Building real-world Agentic AI applications

*The roadmap will evolve as I explore and implement more concepts.*

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM application development |
| LangGraph | Stateful agent and workflow orchestration |
| OpenAI | LLM integration |
| Groq | LLM inference |
| Jupyter Notebook | Interactive experimentation |
| Python-dotenv | Environment variable management |

---

## 🚀 Getting Started

Follow these steps to run the notebooks locally.

### 1. Clone the repository

```bash
git clone https://github.com/Coderamrish/Agentic-AI.git
cd Agentic-AI
```

### 2. Create a virtual environment

**Windows:**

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

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
```

Add the API keys you actually use. Never commit your `.env` file or expose API credentials publicly.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks and follow the learning sequence.

---

## 📁 Project Structure

```text
Agentic-AI/
│
├── 0_test_installation.ipynb
├── 1_bmi_workflow.ipynb
├── 2_simple_llm_workflow.ipynb
├── 3_prompt_chaining.ipynb
│
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```

*The structure will expand as new implementations and experiments are added.*

---

## 🔐 Environment & Security

- API keys are stored in local environment variables.
- `.env` files are excluded through `.gitignore`.
- Virtual environments are not committed.
- Dependencies are documented in `requirements.txt`.

---

## 📈 Progress

This is an actively evolving learning repository. New notebooks, implementations, and experiments will be added as I progress through Agentic AI concepts.

If you're also learning Generative AI, feel free to explore the notebooks and experiment with the implementations.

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
