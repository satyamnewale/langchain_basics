from dotenv import load_dotenv
import os

from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

# Load environment variables
load_dotenv()

# OpenAI model
llm_openai = ChatOpenAI(
    model="gpt-4o-mini"
)

# Hugging Face endpoints
qwen_endpoint = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HF_API_KEY"),
)

# Chat models
qwen = ChatHuggingFace(
    llm=qwen_endpoint,
    temperature=0.7,
    max_tokens=300,
)

# Output parser
parser = StrOutputParser()

# Prompts
notes_prompt = ChatPromptTemplate.from_template(
    "Generate short and simple notes from the following text:\n\n{text}"
)

quiz_prompt = ChatPromptTemplate.from_template(
    "Generate 5 question-answer pairs from the following text:\n\n{text}"
)

merge_prompt = ChatPromptTemplate.from_template(
    """Evaluate and merge the following notes and quiz into a single well-formatted study guide.

Notes:
{notes}

Quiz:
{quiz}
"""
)

# Parallel execution
parallel_chain = RunnableParallel(
    notes=notes_prompt | llm_openai.bind(temperature=0.7, max_tokens=300) | parser,
    quiz=quiz_prompt | qwen | parser,
)

# Merge step
merge_chain = (
    merge_prompt
    | llm_openai.bind(
        temperature=0.2,
        max_tokens=700,
    )
    | parser
)

# Final chain
chain = parallel_chain | merge_chain

# Invoke
result = chain.invoke(
    {
        "text": """The phenomenon of quantum entanglement describes a non-classical correlation between two or more quantum systems in which the measurement outcome of one particle instantaneously constrains the possible outcomes of another, regardless of the spatial separation between them. This behavior arises from the mathematical formalism of the shared wavefunction rather than any physical signal propagating faster than light, thereby preserving causality under the framework of special relativity. Experimental demonstrations based on violations of Bell's inequalities have repeatedly ruled out local hidden-variable theories, supporting the predictions of quantum mechanics. Entanglement serves as a foundational resource in quantum information science, enabling protocols such as quantum teleportation, superdense coding, and quantum key distribution. Modern quantum computers exploit entangled qubits to perform computations that would require exponentially greater resources on classical machines for specific problem classes. However, maintaining entanglement remains challenging because interactions with the surrounding environment introduce decoherence, causing quantum states to lose coherence and reducing computational fidelity. Active research focuses on quantum error correction, fault-tolerant architectures, and topological qubits to mitigate these effects and enable scalable quantum computation capable of solving scientifically and industrially significant problems."""
    }
)

print(result)

# Display graph
chain.get_graph().print_ascii()