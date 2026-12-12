Both **Self-Consistency (SC)** and **Tree of Thoughts (ToT)** are advanced prompting frameworks designed to improve the reasoning capabilities of LLMs beyond simple "Chain of Thought" (CoT) prompting.

---

## 1. Self-Consistency (SC)

Self-consistency is a decoding strategy that replaces the traditional "Greedy Decoding" (picking the single most likely path) with a "majority vote" system.

### How it Works:

- **Diverse Paths:** Instead of asking the model for one answer, you prompt it to generate multiple independent Chain-of-Thought reasoning paths (often by using a higher **Temperature**).
    
- **Aggregation:** The model arrives at different "answers" through these various paths.
    
- **Majority Vote:** The final answer is determined by which conclusion was reached most frequently across all the generated paths.
    

### Why it Works:

Logic-heavy problems often have multiple ways to reach the correct answer but many ways to make a single mistake. By sampling multiple paths, the "marginal" errors in reasoning cancel each other out, while the correct logical conclusion remains consistent.

---

## 2. Tree of Thoughts (ToT)

While Chain of Thought is a **linear** process, Tree of Thoughts is a **branching** process. It allows the model to explore multiple reasoning paths, evaluate them, and even backtrack if a path looks like a dead end.

### The Four Pillars of ToT:

1. **Thought Decomposition:** The model breaks the problem into intermediate "thoughts" (steps).
    
2. **Thought Generator:** For each step, the model generates several potential next steps (branches).
    
3. **State Evaluator:** The model (or a separate "judge" prompt) looks at the current branches and evaluates their quality (e.g., "Sure," "Maybe," or "Impossible").
    
4. **Search Algorithm:** The system uses algorithms like **Breadth-First Search (BFS)** or **Depth-First Search (DFS)** to navigate the tree and find the most promising path to the solution.
    

---

## Summary Comparison

|**Feature**|**Self-Consistency (SC)**|**Tree of Thoughts (ToT)**|
|---|---|---|
|**Structure**|Parallel (Independent paths)|Branching (Interdependent steps)|
|**Correction**|Errors averaged out at the end.|Errors caught mid-process (backtracking).|
|**Complexity**|Low (Multiple calls to a prompt).|High (Requires a search algorithm/loop).|
|**Best For**|Math and Logic with clear answers.|Creative problem solving (Crosswords, Sudoku, Planning).|

To put it simply: **Self-Consistency** asks ten people for the answer and takes the most common one. **Tree of Thoughts** explores a maze by trying different paths, marking the dead ends, and doubling back to try a better route.