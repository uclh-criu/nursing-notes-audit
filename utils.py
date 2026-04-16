import pandas as pd
import re

# Helper classes and functions
class HFResponse:
    """Unified response wrapper for HuggingFace outputs."""
    def __init__(self, text):
        self.text = text
        class Choice:
            def __init__(self, text):
                class Message:
                    def __init__(self, text):
                        self.content = text
                self.message = Message(text)
        self.choices = [Choice(text)]

def _extract_hf_text(outputs):
    """Extract text from HuggingFace pipeline output."""
    if isinstance(outputs, list) and outputs:
        return outputs[0].get('generated_text', '') if isinstance(outputs[0], dict) else str(outputs[0])
    return outputs.get('generated_text', '') if isinstance(outputs, dict) else str(outputs)

def _extract_response_text(response):
    """Extract text from unified response object."""
    if hasattr(response.choices[0], 'message'):
        text = response.choices[0].message.content
    else:
        text = getattr(response, 'text', str(response))
    
    # Ensure we return a string, not a list
    if isinstance(text, list):
        text = ' '.join(str(item) for item in text)
    elif not isinstance(text, str):
        text = str(text)
    
    return text

def _compare_predictions(predictions, gold_standard_df, note_id, quality_criteria):
    """Compare predictions with gold standard and return comparison dict."""
    note_gold = gold_standard_df[gold_standard_df['Note_ID'] == str(note_id)]
    comparisons = {}
    
    for criterion in quality_criteria:
        predicted = predictions.get(criterion, 'Not Found')
        gold_row = note_gold[note_gold['Criterion'] == criterion]
        
        if not gold_row.empty:
            gold_standard = gold_row.iloc[0]['Gold_Standard']
            comparisons[criterion] = {
                'predicted': predicted,
                'gold_standard': gold_standard,
                'correct': predicted == gold_standard
            }
    
    return comparisons

# Main functions
def create_gold_standard_from_df(df, quality_criteria, note_ids):
    """Create gold standard dataframe from the main dataframe for specific note IDs."""
    return pd.DataFrame([
        {'Note_ID': str(note_id), 'Criterion': criterion, 'Gold_Standard': row[criterion]}
        for note_id in note_ids
        for _, row in df[df['id'] == note_id].iterrows()
        for criterion in quality_criteria
    ])

def create_examples_from_df(df, quality_criteria, note_ids=None):
    """Create formatted examples from the dataframe for the prompt."""
    df_subset = df[df['id'].isin(note_ids)] if note_ids else df
    examples = []
    
    for _, row in df_subset.iterrows():
        example_text = f"\n--- Example {row['id']} ---\n"
        example_text += f"Note:\n{row['note']}\n\n"
        example_text += "Quality Criteria Assessment:\n"
        for criterion in quality_criteria:
            example_text += f"- {criterion}: {row[criterion]}\n"
        examples.append(example_text)
    
    return "\n".join(examples)

def get_system_prompt():
    """Get the system prompt for the LLM."""
    return 'You are a nursing manager carrying out an audit of nursing documentation in a hospital. You will be provided with a note and some quality criteria statements. Your task is to decide whether the quality criteria have been met.'

def create_full_prompt(df, quality_criteria, note_ids=None, note_to_evaluate=None, note_id_to_evaluate=None):
    """Create the complete prompt with examples and the note to evaluate."""
    examples = create_examples_from_df(df, quality_criteria, note_ids)
    full_prompt = f"Below are some examples of notes with the corresponding quality criteria assessments:\n{examples}"
    
    # Add the note to be evaluated
    if note_id_to_evaluate is not None:
        note_row = df[df['id'] == note_id_to_evaluate]
        if note_row.empty:
            raise ValueError(f"Note ID {note_id_to_evaluate} not found in dataframe")
        note_to_evaluate = note_row.iloc[0]['note']
    
    if note_to_evaluate:
        full_prompt += "\n\n--- Note to Evaluate ---\n"
        full_prompt += f"Note:\n{note_to_evaluate}\n\n"
        full_prompt += "Please evaluate this note against each of the following quality criteria:\n"
        full_prompt += "\n".join(f"- {criterion}" for criterion in quality_criteria)
        full_prompt += "\n\nFor each criterion, respond with either 'Met' or 'Unmet'."
    
    return full_prompt

def evaluate_note_with_llm(provider, client, df, quality_criteria, example_note_ids, note_id_to_evaluate, model="gpt-5-mini", temperature=None):
    """Evaluate a note using either OpenAI or HuggingFace models."""
    prompt = create_full_prompt(df, quality_criteria, note_ids=example_note_ids, note_id_to_evaluate=note_id_to_evaluate)
    system_prompt = get_system_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    
    if provider == 'openai':
        api_params = {"model": model, "messages": messages}
        if temperature is not None:
            api_params["temperature"] = temperature
        return client.chat.completions.create(**api_params)
    
    elif provider == 'hf':
        hf_params = {"max_new_tokens": 500}
        if temperature is not None:
            hf_params["temperature"] = temperature
        outputs = client(messages, **hf_params)
        return HFResponse(_extract_hf_text(outputs))
    
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'openai' or 'hf'.")

def parse_llm_response(response_text, quality_criteria):
    """Parse LLM response to extract assessments."""
    assessments = {}
    
    # Ensure response_text is a string
    if isinstance(response_text, list):
        response_text = ' '.join(str(item) for item in response_text)
    elif not isinstance(response_text, str):
        response_text = str(response_text)
    
    response_lower = response_text.lower()
    
    for criterion in quality_criteria:
        # Try regex patterns
        patterns = [
            rf"{re.escape(criterion)}.*?[:*]?\s*\*?\*?(Met|Unmet)\*?\*?",
            rf"{re.escape(criterion)}.*?:\s*(Met|Unmet)",
            rf"{re.escape(criterion)}.*?((?:Met|Unmet))",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
            if match and match.group(1).lower() in ['met', 'unmet']:
                assessments[criterion] = 'Met' if match.group(1).lower() == 'met' else 'Unmet'
                break
        else:
            # Fallback: find criterion and nearest Met/Unmet
            idx = response_lower.find(criterion.lower())
            if idx != -1:
                snippet = response_text[max(0, idx-100):idx+300]
                matches = list(re.finditer(r'\b(Met|Unmet)\b', snippet, re.IGNORECASE))
                for match in matches:
                    if match.start() > (idx - max(0, idx-100)):
                        assessments[criterion] = 'Met' if match.group(1).lower() == 'met' else 'Unmet'
                        break
    
    return assessments

def evaluate_all_notes(provider, client, df, quality_criteria, gold_standard_df, example_note_ids, model="gpt-5-mini", temperature=None):
    """End-to-end evaluation: evaluate all notes not in examples and compare with gold standard."""
    note_ids_to_evaluate = [nid for nid in df['id'].tolist() if nid not in example_note_ids]
    
    print(f"Using notes {example_note_ids} as examples")
    print(f"Evaluating {len(note_ids_to_evaluate)} notes: {note_ids_to_evaluate}\n")
    
    all_predictions = []
    all_gold_standards = []
    per_note_results = {}
    
    for note_id in note_ids_to_evaluate:
        print(f"Evaluating note {note_id}...")
        
        try:
            response = evaluate_note_with_llm(provider, client, df, quality_criteria, example_note_ids, note_id, model, temperature)
            response_text = _extract_response_text(response)
            predictions = parse_llm_response(response_text, quality_criteria)
            
            comparisons = _compare_predictions(predictions, gold_standard_df, note_id, quality_criteria)
            
            note_correct = sum(1 for comp in comparisons.values() if comp['correct'])
            note_total = len(comparisons)
            
            for comp in comparisons.values():
                all_predictions.append(comp['predicted'])
                all_gold_standards.append(comp['gold_standard'])
            
            note_accuracy = note_correct / note_total if note_total > 0 else 0
            per_note_results[note_id] = {
                'accuracy': note_accuracy,
                'correct': note_correct,
                'total': note_total,
                'comparisons': comparisons,
                'raw_response': response_text
            }
            
            print(f"  Note {note_id} accuracy: {note_accuracy:.2%} ({note_correct}/{note_total})")
            
        except Exception as e:
            print(f"  Error evaluating note {note_id}: {str(e)}")
            per_note_results[note_id] = {'accuracy': 0, 'error': str(e)}
    
    # Calculate overall and per-criterion accuracy
    overall_correct = sum(1 for p, g in zip(all_predictions, all_gold_standards) if p == g)
    overall_accuracy = overall_correct / len(all_predictions) if all_predictions else 0
    
    criterion_accuracies = {}
    for criterion in quality_criteria:
        criterion_pairs = [
            (per_note_results[nid]['comparisons'][criterion]['predicted'],
             per_note_results[nid]['comparisons'][criterion]['gold_standard'])
            for nid in note_ids_to_evaluate
            if nid in per_note_results and 'comparisons' in per_note_results[nid]
            and criterion in per_note_results[nid]['comparisons']
        ]
        if criterion_pairs:
            criterion_correct = sum(1 for p, g in criterion_pairs if p == g)
            criterion_accuracies[criterion] = criterion_correct / len(criterion_pairs)
    
    return {
        'overall_accuracy': overall_accuracy,
        'overall_correct': overall_correct,
        'overall_total': len(all_predictions),
        'per_note_results': per_note_results,
        'per_criterion_accuracy': criterion_accuracies,
        'example_note_ids': example_note_ids,
        'evaluated_note_ids': note_ids_to_evaluate
    }

def create_predictions_table(results, quality_criteria, detailed=False):
    """Create a DataFrame table showing predictions.
    
    Args:
        detailed: If True, shows separate columns for Predicted/Gold/Match
    """
    data = []
    for note_id in sorted(results['evaluated_note_ids']):
        note_result = results['per_note_results'].get(note_id, {})
        row = {'Note_ID': note_id}
        
        if 'comparisons' in note_result:
            for criterion in quality_criteria:
                comp = note_result['comparisons'].get(criterion)
                if comp:
                    if detailed:
                        row[f"{criterion} (Predicted)"] = comp['predicted']
                        row[f"{criterion} (Gold)"] = comp['gold_standard']
                        row[f"{criterion} (Match)"] = "✓" if comp['correct'] else "✗"
                    else:
                        status = "✓" if comp['correct'] else f"✗ (Gold: {comp['gold_standard']})"
                        row[criterion] = f"{comp['predicted']} {status}"
                else:
                    if detailed:
                        row[f"{criterion} (Predicted)"] = "N/A"
                        row[f"{criterion} (Gold)"] = "N/A"
                        row[f"{criterion} (Match)"] = "N/A"
                    else:
                        row[criterion] = "N/A"
        else:
            # Error case
            for criterion in quality_criteria:
                if detailed:
                    row[f"{criterion} (Predicted)"] = "Error"
                    row[f"{criterion} (Gold)"] = "N/A"
                    row[f"{criterion} (Match)"] = "N/A"
                else:
                    row[criterion] = "Error"
            row['Error'] = note_result.get('error', 'Unknown error')
        
        data.append(row)
    
    return pd.DataFrame(data)

def create_detailed_predictions_table(results, quality_criteria):
    """Create a detailed DataFrame table showing predictions and gold standards side by side."""
    return create_predictions_table(results, quality_criteria, detailed=True)

def print_evaluation_summary(results):
    """Print a summary of the evaluation results."""
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    
    print(f"\nOverall Accuracy: {results['overall_accuracy']:.2%} ({results['overall_correct']}/{results['overall_total']})")
    
    print(f"\nPer-Note Accuracy:")
    print("-" * 70)
    for note_id, note_result in results['per_note_results'].items():
        if 'accuracy' in note_result:
            print(f"  Note {note_id}: {note_result['accuracy']:.2%} ({note_result.get('correct', 0)}/{note_result.get('total', 0)})")
        else:
            print(f"  Note {note_id}: Error - {note_result.get('error', 'Unknown error')}")
    
    print(f"\nPer-Criterion Accuracy:")
    print("-" * 70)
    for criterion, accuracy in results['per_criterion_accuracy'].items():
        print(f"  {criterion}: {accuracy:.2%}")
    
    print("\n" + "="*70)
