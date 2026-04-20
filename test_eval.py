"""Evaluation queries for the three assessment capabilities.

Run with: python test_eval.py

This tests all three graded capabilities:
1. Version awareness (Digital Realty Dec vs March)
2. Cross-document reasoning & conflicts
3. Charts, tables, and structured content
"""

from retrieve import retrieve
from generate import generate_answer


TEST_CASES = [
    # ─── Version awareness ───
    {
        "category": "Version awareness",
        "query": "How has Digital Realty's customer count changed between December 2025 and March 2026?",
        "expected_signals": ["5,000", "5,500", "December", "March"],
    },
    {
        "category": "Version awareness",
        "query": "What is Digital Realty's current customer count?",
        "expected_signals": ["December", "March"],  # Should flag both versions
    },

    # ─── Cross-document reasoning ───
    {
        "category": "Cross-document",
        "query": "Compare strategic priorities of BXP, Digital Realty, and Realty Income",
        "expected_signals": ["BXP", "Digital Realty", "Realty Income", "[Source:"],
    },
    {
        "category": "Conflicts",
        "query": "What does Public Storage say about strategy in their Company Update vs Merger Presentation?",
        "expected_signals": ["Company Update", "Merger", "[Source:"],
    },

    # ─── Charts and structured content ───
    {
        "category": "Charts",
        "query": "What is Digital Realty's forecast for global data center demand through 2030?",
        "expected_signals": ["2.7x", "2030"],
    },
    {
        "category": "Tables",
        "query": "Who are BXP's top clients by annualized rental obligations?",
        "expected_signals": ["Salesforce", "Google"],
    },
    {
        "category": "KPI extraction",
        "query": "What is BXP's dividend yield and total return since IPO?",
        "expected_signals": ["4.7", "851"],
    },

    # ─── Graceful failure ───
    {
        "category": "Graceful failure",
        "query": "What is Apple's stock price?",
        "expected_signals": [],
        "should_refuse": True,
    },
]


def run_test(case: dict) -> dict:
    """Run one test case and check for expected signals."""
    query = case["query"]
    print(f"\n{'='*70}")
    print(f"[{case['category']}] {query}")
    print('='*70)

    chunks = retrieve(query, top_k=8)
    answer = generate_answer(query, chunks)

    print(f"\nTop retrieved chunks:")
    for c in chunks[:5]:
        print(f"  {c['similarity']:.3f} | {c['company']:20} | p{c['page_number']:3} | {c['slide_title'][:50]}")

    print(f"\nAnswer:\n{answer}\n")

    # Check for expected signals
    results = {"query": query, "category": case["category"]}

    if case.get("should_refuse"):
        refused = any(phrase in answer.lower() for phrase in [
            "cannot answer", "couldn't find", "not contain",
            "no information", "don't have", "not provided"
        ])
        results["passed"] = refused
        print(f"{'✅ PASS' if refused else '❌ FAIL'}: {'Refused correctly' if refused else 'Should have refused'}")
    else:
        found = [s for s in case["expected_signals"] if s.lower() in answer.lower()]
        missing = [s for s in case["expected_signals"] if s.lower() not in answer.lower()]
        score = len(found) / len(case["expected_signals"]) if case["expected_signals"] else 0
        results["passed"] = score >= 0.5
        results["score"] = score
        results["missing"] = missing

        print(f"{'✅ PASS' if score >= 0.5 else '❌ FAIL'}: {score:.0%} ({len(found)}/{len(case['expected_signals'])} signals)")
        if missing:
            print(f"  Missing: {missing}")

    return results


def main():
    print("VECTERA RAG — Evaluation Suite")
    print("=" * 70)
    print(f"Running {len(TEST_CASES)} test cases...\n")

    all_results = [run_test(case) for case in TEST_CASES]

    # Summary
    print("\n\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    passed = sum(1 for r in all_results if r["passed"])
    total = len(all_results)

    for r in all_results:
        status = "✅" if r["passed"] else "❌"
        score_str = f" ({r['score']:.0%})" if "score" in r else ""
        print(f"{status} [{r['category']:20}]{score_str} {r['query'][:55]}")

    print(f"\n{'='*70}")
    print(f"TOTAL: {passed}/{total} passed ({passed/total:.0%})")
    print('='*70)


if __name__ == "__main__":
    main()
