# Demo Scenarios — Agentic RAG for Higher Education Admission Guidance

## Scenario 1: Personalized AI Master's Inquiry (with Unspecified GPA Scale)
- **Question:** *"I completed a BSc in CSE with a 3.4 CGPA. Can I apply for a master's program in AI at the University of Toronto?"*
- **Profile:** Previous Degree = `BSc`, Discipline = `Computer Science and Engineering`, CGPA = `3.4` (scale left blank), Preferred Level = `Master's`, Target Program = `AI / Computer Science`.
- **Expected Agentic Behavior:**
  - **Agent 1:** Identifies `personalized_preparation` / `academic_eligibility`, notes missing GPA scale and missing English test score.
  - **Agent 2:** Retrieves diverse UofT Computer Science / graduate admission passages.
  - **Agent 3:** Rejects unrelated departments (e.g., Landscape Architecture, Visual Studies), checks sufficiency.
  - **Agent 4:** Marks GPA comparison as `ACTION_NEEDED` (does not assume Bangladeshi/external 3.4 == Canadian 3.4 without equivalency) and provides grounded next steps.

## Scenario 2: Underspecified Master's Question
- **Question:** *"What are the admission requirements for a master's program?"*
- **Expected Agentic Behavior:**
  - **Agent 1:** Sets `program_name = None` and `clarification_needed = True` because UofT graduate requirements vary by department.
  - **Agent 3 & 4:** Surfaces general School of Graduate Studies (SGS) requirements if supported while asking the student to specify a program.

## Scenario 3: Out-of-Scope University
- **Question:** *"What are the graduate admission requirements for Computer Science at McGill University?"*
- **Expected Agentic Behavior:**
  - Clearly informs the student that the knowledge base only covers the University of Toronto and does not fabricate McGill policies.
