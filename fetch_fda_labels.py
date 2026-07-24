"""
Fetch FDA labels module.

step 1 of the pipeline to fetch FDA labels from the openFDA API. This module is responsible for retrieving the labels and save it as local JSON file(data/drug_labels.json).


"""

import json
import time
from pathlib import Path

import requests

DRUGS=[
    "metformin",
    "ibuprofen",
    "warfarin",
    "acetaminophen",
    "aspirin",
    "atosvastatin",
    "lisinopril",
    "omeprazole",
    "azithromycin",
    "lisinopril"
]

FIELDS=[
    "indications_and_usage",
    "contraindications",
    "warnings"
    "warnings_and_cautions",
    "adverse_reactions",
    "dosage and administration",
    "drug_interactions",
    "pregnancy",
    "pediatric use",
]

FDA_URL="https://api.fda.gov/drug/label.json"

def fetch_drug_labels(drug_name:str):
    """
    Fetch upto 2  drug labels records for one drug and flatten the useful section."""
    params={
        "search":f"openfda.generic_name:{drug_name}",
        "limit":2,
    }
    response=requests.get(FDA_URL,params=params)
    if response.status_code==200:
        data=response.json()
        return data["results"]
    else:
        print(f"Failed to fetch labels for {drug_name}. Status code: {response.status_code}")
        return []
    

def main():
    """
    Main function to fetch drug labels for a list of drugs and save them to a JSON file.
    """
    all_labels=[]
    for drug in DRUGS:
        print(f"Fetching labels for {drug}...")
        labels=fetch_drug_labels(drug)
        all_labels.extend(labels)
        time.sleep(1)  # To avoid hitting the API rate limit

    # Save the fetched labels to a local JSON file
    output_path=Path("data/drug_labels.json")
    output_path.parent.mkdir(parents=True,exist_ok=True)
    with open(output_path,"w") as f:
        json.dump(all_labels,f,indent=4)
    print(f"Saved {len(all_labels)} drug labels to {output_path}")


if __name__=="__main__":
    main()