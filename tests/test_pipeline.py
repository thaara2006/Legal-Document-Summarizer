import os
import sys
from backend.app import (
    clean_text,
    build_evidence_pipeline,
    print_source_pipeline,
    generate_summary
)

SAMPLE_JUDGMENT = """
IN THE HIGH COURT OF JUDICATURE AT MADRAS
CIVIL APPEAL NO. 1842 OF 2026
(Arising out of Special Leave Petition (C) No. 9412 of 2024)

RAMESH CHANDRA SHARMA  ... APPELLANT
VERSUS
STATE OF MADHYA PRADESH & ORS.  ... RESPONDENTS

JUDGMENT
DEVENDRA KUMAR UPADHYAYA, J.

1. Leave granted. This appeal arises out of the final judgment and order dated 14th February 2025 passed by the High Court in Writ Petition No. 5812 of 2024, whereby the High Court dismissed the appellant's petition challenging the summary removal of his name from the revenue records.

2. The appellant claims ownership and lawful title over the suit property bearing Survey No. 412/1, measuring 3.45 hectares in District Sehore, on the basis of a registered sale deed executed in the year 2018 for a consideration of Rs. 45,00,000. Following the execution of the sale deed, the appellant entered into physical possession of the property and obtained mutation entry No. 104 in his favor in the revenue records on 12th May 2018.

3. The respondents contended before the revenue authority that the suit property formed part of a reserved forest area under Section 4 of the Indian Forest Act, 1927, and that any private sale transaction executed without state sanction was void ab initio. The Tahsildar initiated suo motu revenue proceedings under Section 115 of the Madhya Pradesh Land Revenue Code, 1959.

4. On 1st February 2024, the Tahsildar passed an ex-parte order cancelling the appellant's mutation entry No. 104 and directing the land to be re-entered as government forest land. The appellant was neither issued any prior show-cause notice nor afforded an opportunity of personal hearing before the impugned entry cancellation was executed.

5. The appellant approached the District Court seeking injunctive relief in Civil Suit No. 327 of 2024, but the application was rejected on jurisdictional grounds. The appellant thereafter filed Writ Petition No. 5812 of 2024 before the High Court, requesting that the Tahsildar's order dated 1st February 2024 be quashed and that the respondents be directed to recognize his lawful possession over the disputed property. The High Court dismissed the writ petition on the sole ground that an alternative statutory remedy was available before the Sub-Divisional Officer.

6. We have heard learned counsel for the parties and examined the material available on record. The principal question for consideration is whether an entry of title in revenue records standing in favor of a registered purchaser for over six years can be unilaterally deleted without adhering to principles of natural justice.

7. After examining the records, the Court found that the Tahsildar acted in gross violation of the principles of natural justice. A revenue authority exercising statutory powers under Section 115 of the Land Revenue Code cannot adjudicate complex questions of forest title or invalidate registered conveyances without issuing notice to the recorded owner. The High Court committed a manifest error of law in failing to exercise its extraordinary jurisdiction under Article 226 when a blatant violation of natural justice was established on the face of the record.

8. Consequently, the appeal is allowed in part. The impugned judgment of the High Court and the order dated 1st February 2024 passed by the Tahsildar are hereby quashed and set aside. The revenue authority is directed to restore mutation entry No. 104 in favor of the appellant within four weeks from today and to recognize his possession over the property, subject to any final declaration of title in a properly instituted civil suit. No order as to costs. All connected applications stand disposed of.
"""

def main():
    text = clean_text(SAMPLE_JUDGMENT)
    
    # 1. Run pipeline selection
    brief_ev, detailed_ev, doc_len, num_units, sel_brief, sel_detailed = build_evidence_pipeline(text)
    
    # Print Step 1 Pipeline Output
    print_source_pipeline(doc_len, num_units, sel_brief, sel_detailed, brief_ev, detailed_ev)
    
    # 2. Run generation for Brief
    print("Generating Brief Summary...")
    brief_summary = generate_summary(text, detailed=False)
    
    # 3. Run generation for Detailed
    print("Generating Detailed Summary...")
    detailed_summary = generate_summary(text, detailed=True)
    
    print("\n" + "=" * 60)
    print("FINAL GENERATED OUTPUTS")
    print("=" * 60)
    
    print("\n---------------- BRIEF SUMMARY ----------------")
    print(brief_summary)
    
    print("\n---------------- DETAILED SUMMARY ----------------")
    print(detailed_summary)
    
    print("\n" + "=" * 60)
    
    # Checks
    bw = len(brief_summary.split())
    dw = len(detailed_summary.split())
    print(f"\n[CHECKS]")
    print(f"  - Brief word count    : {bw} words")
    print(f"  - Detailed word count : {dw} words")
    print(f"  - Detailed > Brief?   : {dw > bw} ({dw / max(1, bw):.2f}x ratio)")
    print(f"  - Outputs distinct?   : {brief_summary.strip() != detailed_summary.strip()}")

if __name__ == "__main__":
    main()
