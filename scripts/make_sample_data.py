"""Create a deliberately messy sample folder to test the agent: python scripts/make_sample_data.py"""
from pathlib import Path

ROOT = Path("data/inbox")
FILES = {
    "Downloads/scan_001.txt": "INVOICE #2024-118\nDate: 2024-03-12\nBill to: Acme Corp\nCloud hosting March 2024: 1,250.00 EUR\nVAT 20%: 250.00 EUR\nTotal due: 1,500.00 EUR\nPayment terms: 30 days.",
    "Desktop/new doc (3).txt": "INVOICE #2024-131\nDate: 2024-04-09\nBill to: Globex SA\nConsulting services, 5 days: 4,000.00 EUR\nTotal due: 4,800.00 EUR incl. VAT.",
    "misc/facture_mai.txt": "FACTURE N° 2024-140\nDate : 15/05/2024\nClient : Initech\nLicences logicielles : 900,00 EUR HT\nTotal TTC : 1 080,00 EUR",
    "Downloads/cv_final_v2.txt": "Jane Doe - Senior Data Engineer\nExperience: 7 years building data platforms (Spark, Airflow, dbt).\nEducation: MSc Computer Science.\nSkills: Python, SQL, AWS, Kafka.",
    "old/candidate.md": "# John Smith\nBackend Developer - 4 years of Java and Spring Boot.\nProjects: payment microservices, REST APIs.\nLanguages: English, French.",
    "Desktop/meeting.txt": "Project Apollo - weekly sync 2024-05-02\nAttendees: Ana, Ben, Chloe\nDecisions: migrate ingestion to Kafka by June.\nAction items: Ben to draft architecture, Chloe to estimate costs.",
    "stuff/notes 12.txt": "Apollo sync 2024-05-09\nKafka POC works, latency 40ms. Risk: team capacity in June.\nNext: Ana to present budget to steering committee.",
    "misc/contract_signed.txt": "SERVICE AGREEMENT\nThis agreement is made on 2024-01-15 between Meritech Ltd (Provider) and Acme Corp (Client).\nTerm: 12 months. Confidentiality: both parties agree... Termination: 60 days notice.",
    "Downloads/nda.txt": "MUTUAL NON-DISCLOSURE AGREEMENT\nEffective date: 2024-02-01. Parties: Meritech Ltd and Globex SA.\nThe parties agree to protect confidential information for 3 years.",
    "Desktop/q1.csv": "month,revenue,costs\n2024-01,120000,80000\n2024-02,135000,82000\n2024-03,150000,90000\n",
    "old/report_draft.md": "# Q1 2024 Financial Report\nRevenue grew 25% quarter over quarter driven by consulting.\nMargins improved to 40%. Outlook: hiring 3 engineers in Q2.",
    "stuff/copy of scan_001.txt": None,  # exact duplicate, filled below
}


def main():
    for rel, content in FILES.items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if content is not None else FILES["Downloads/scan_001.txt"], encoding="utf-8")
    print(f"Created {len(FILES)} files under {ROOT.resolve()}")


if __name__ == "__main__":
    main()
