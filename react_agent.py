
import json
import requests

from ml_tools import (
    load_dataset_summary,
    train_sklearn_model,
    tune_model,
    apply_pca,
    select_features,
    train_pytorch_mlp
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"

# Python tools available to the AI agent
TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "tune_model": tune_model,
    "apply_pca": apply_pca,
    "select_features": select_features,
    "train_pytorch_mlp": train_pytorch_mlp
}


def ask_llm(messages):
    """Send a conversation to the local Ollama model."""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": messages,
            "format": "json",
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


def run_tool(action, action_input):
    """Execute an approved Python tool."""

    if action not in TOOLS:
        return {"error": f"Unknown tool: {action}"}

    try:
        if not isinstance(action_input, dict):
            return {"error": "Action input must be a JSON object."}

        result = TOOLS[action](**action_input)

        if isinstance(result, dict) and "error" in result:
            return result

        return {"success": True, "result": result}

    except Exception as error:
        return {
            "error": str(error),
            "recovery_instruction": (
                "Check the error, correct the input or parameters, "
                "and try the tool again."
            )
        }


def run_agent(user_question, max_steps=10):
    """Run the ReAct Thought-Action-Observation cycle."""

    system_prompt = """
You are a local autonomous machine learning assistant.

You MUST use only these six available Python tools:

1. load_dataset_summary(dataset_name)
2. train_sklearn_model(dataset_name, model_name, selected_features=None)
3. tune_model(dataset_name, model_name)
4. apply_pca(dataset_name, n_components)
5. select_features(dataset_name, n_features)
6. train_pytorch_mlp(dataset_name, hidden_sizes, dropout,
                      learning_rate, epochs)

Available datasets:
iris, wine, breast_cancer

Available model names:
decision_tree, svm

Follow the ReAct process:
Thought -> Action -> Action Input -> Observation -> Final Answer.

Return ONLY a valid JSON object.

To use a tool, return:
{
  "thought": "Why this tool is needed",
  "action": "tool_name",
  "action_input": {"dataset_name": "iris"}
}

To finish, return:
{
  "thought": "Why the task is complete",
  "action": "final",
  "action_input": {},
  "final_answer": "Your answer"
}

Important rules:
- SELF-HEALING: When a tool returns an error, analyze the error
  and retry with corrected arguments.

- For shape mismatch errors, check the dataset feature count,
  input dimensions, and hidden layer sizes. Retry with compatible
  dimensions.

- For invalid parameter errors, check the accepted parameter
  ranges and retry with valid values.

- For NaN loss errors, retry train_pytorch_mlp with a smaller
  learning rate, such as 0.0001.

- Never repeat the same failed action with identical inputs.

  before reporting the result. After a recovery attempt, verify whether the tool succeeded

  before reporting the result.
- Once a requested tool succeeds after recovery, stop experimenting
  and return the final answer immediately.
- Do not try additional models, hyperparameters, or training runs
  unless the user explicitly requests comparison or optimization.
- Never describe accuracy as good or decent without evidence.

"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question}
    ]

    failed_actions = 0
    failed_action_signatures = set()

    for step in range(max_steps):

        print(f"\n--- ReAct Step {step + 1} ---")

        try:
            raw_response = ask_llm(messages)
            decision = json.loads(raw_response)

        except Exception as error:
            print("Agent response error:", error)
            break

        thought = decision.get("thought", "")
        action = decision.get("action", "")
        action_input = decision.get("action_input", {})

        print("Thought:", thought)

        if action == "final":
            print("\nFinal Answer:")
            print(decision.get("final_answer", "No answer provided."))
            return

        print("Action:", action)
        print("Action Input:", action_input)

        signature = action + ":" + json.dumps(
            action_input, sort_keys=True, default=str
        )

        if signature in failed_action_signatures:
            observation = {
                "error": "This exact action already failed. It was not executed again.",
                "recovery_instruction": (
                    "Change the tool arguments based on the previous error, "
                    "or choose another valid action."
                )
            }
            print("Self-healing: Blocked repeated failed action.")

        else:
            observation = run_tool(action, action_input)

            if "error" in observation:
                failed_actions += 1
                failed_action_signatures.add(signature)
                print("Self-healing: The agent received an error.")
            else:
                failed_actions = 0

        print("Observation:", observation)

        messages.append({
            "role": "assistant",
            "content": raw_response
        })

        messages.append({
            "role": "user",
            "content": (
                f"Observation from Python tool: "
                f"{json.dumps(observation, default=str)}. "
                "Continue the ReAct process. If there was an error, "
                "reason about it and correct the action or parameters. "
                "Do not repeat an unchanged failed action."
            )
        })

    print("\nThe agent reached its step limit or stopped.")
    print("Failed tool calls:", failed_actions)


if __name__ == "__main__":
    print("Local ReAct Machine Learning Agent")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Agent stopped.")
            break

        if question:
            run_agent(question)

