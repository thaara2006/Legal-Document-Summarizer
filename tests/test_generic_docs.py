import os
import time

from backend.app import generate_summary


def run_test(name, text):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    for mode in ("brief", "detailed"):
        start = time.perf_counter()

        result = generate_summary(
            text,
            detailed=(mode == "detailed")
        )

        elapsed = time.perf_counter() - start

        print(f"\n--- {mode.upper()} ({elapsed:.2f}s) ---")
        print(result)

        if elapsed > 80:
            print("[WARNING] This output exceeded the 80-second target.")


def test_multi_document_types():

    # 1. Court judgment from the test set.
    judgment_path = "dataset/IN-Abs/test-data/judgement/1181.txt"

    if os.path.exists(judgment_path):
        with open(
            judgment_path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:
            judgment = f.read()

        run_test(
            "TEST 1 — COURT JUDGMENT / ORDER",
            judgment
        )
    else:
        print(
            f"[WARNING] Test judgment not found: {judgment_path}"
        )

    # 2. Legal notice.
    legal_notice = (
        "LEGAL NOTICE UNDER SECTION 138 OF THE NEGOTIABLE INSTRUMENTS ACT. "
        "To Mr. R. Sharma, Managing Director, Apex Tech Solutions Pvt Ltd. "
        "M/s Global Supplies Corp supplied electronic hardware under Invoice "
        "No. GS/2023/889 dated January 15, 2023, for Rs. 12,50,000. "
        "The recipient issued Cheque No. 445012 dated March 1, 2023. "
        "The cheque was returned unpaid on March 4, 2023, with the endorsement "
        "Funds Insufficient. The recipient is called upon to pay Rs. 12,50,000 "
        "within fifteen (15) days of receipt of the notice. Failing payment, "
        "the sender states that criminal prosecution under Section 138 of the "
        "Negotiable Instruments Act, 1881, and civil recovery proceedings "
        "with interest at 18% per annum and legal costs will be initiated."
    )

    run_test(
        "TEST 2 — LEGAL NOTICE",
        legal_notice
    )

    # 3. Commercial lease.
    contract = (
        "COMMERCIAL PROPERTY LEASE AGREEMENT. "
        "This Agreement is executed on April 1, 2022 between Prime Realty "
        "Holdings and Horizon Logistics India Ltd. The lessor leases warehouse "
        "space comprising 15,000 sq ft at Plot 45, Industrial Zone, Gurgaon, "
        "for 5 years commencing May 1, 2022. The monthly rent is Rs. 3,00,000 "
        "payable on or before the 5th day of each month. The security deposit "
        "is Rs. 18,00,000. Either party may terminate the Agreement by giving "
        "three (3) months written notice. If rent remains unpaid for more "
        "than thirty (30) days, the lessor may terminate the tenancy, forfeit "
        "the security deposit and re-enter the premises."
    )

    run_test(
        "TEST 3 — COMMERCIAL LEASE",
        contract
    )

    # 4. Statutory text.
    statute = (
        "THE INFORMATION TECHNOLOGY RULES, 2021. Rule 3 requires an "
        "intermediary to publish rules, privacy policy and user agreement. "
        "The intermediary must inform users at least once in a year about "
        "non-compliance and termination rights. Cyber security incidents "
        "must be reported to CERT-In in accordance with applicable directions. "
        "Failure to observe the due diligence rules may result in loss of "
        "safe harbour protection under Section 79 of the Information "
        "Technology Act, 2000."
    )

    run_test(
        "TEST 4 — STATUTORY DOCUMENT",
        statute
    )

    print("\n" + "=" * 70)
    print("ALL DOCUMENT-TYPE TESTS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    test_multi_document_types()
