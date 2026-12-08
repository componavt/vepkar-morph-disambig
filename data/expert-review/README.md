[Читать на русском](README.ru.md)

# Veps expert-review cards

[vep-context-cards.jsonl](vep-context-cards.jsonl) contains 30 Veps cards reviewed by one expert. Each UTF-8 JSON line contains one card. Each card follows one word occurrence in a VepKar sentence. The occurrences were selected to illustrate different kinds of morphological ambiguity.

## How the cards were reviewed

At K0, the expert saw the isolated word and marked each candidate as admissible, inadmissible, or unclear. The application then showed progressively longer fragments at K1, K2, and K3, followed by the full sentence (FULL). For each new fragment, the expert could revise the marks and choose one analysis, select several equally suitable analyses, indicate that more context was needed, or indicate that a suitable analysis was missing. From K2 onward, the application carried over the admissibility marks from the previous review of the same card. The expert entered the decision and selection at each new fragment.

## Fields

| Field | Meaning |
| --- | --- |
| `card_id`, `language`, `word` | Card ID, Veps language code, and target word. |
| `text_id`, `word_id` | Text and word occurrence IDs in VepKar. |
| `candidates` | Candidate codes used in the responses, VepKar morphological tags (`gramset`), and the original Russian labels. |
| `levels` | The context fragments in order. The target is in square brackets in application fragments. `full_context` marks levels that contain the full sentence, which may first appear before FULL. |
| `levels[].questions` | Original Russian questions about admissibility and choice, including the prompt for a missing analysis when it was offered. |
| `levels[].response` | `admissibility` maps candidate codes to `yes`, `no`, or `unclear`. From K1 onward, `decision` is `single`, `multiple`, `insufficient`, or `missing`, and `selected` lists the chosen candidate codes. `proposed_analysis` contains the expert's suggested analysis when provided. At K0, `recognition` records the answer to the optional recognition question, or `null` for an unanswered question. |
| `levels[].repeat_of` | An earlier level with the same fragment. Here `questions` is empty and `response` is `null`. Use the response from the referenced level. |

See card `VEP-B1v8-11` for *pestas*, where the expert selected three candidates at K1 and only the passive at K2.

The Veps fragments and morphological candidates come from the Open Corpus of Veps and Karelian Languages (VepKar), distributed in [Dictorpus Data](https://github.com/componavt/dictorpus-data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The fragments are shortened to the contexts shown in the review. The JSONL combines these materials with the expert's responses.
