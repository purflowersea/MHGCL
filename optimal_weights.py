
DATASET_OPTIMAL_WEIGHTS = {
    "drugbank": {
        "knowledge_weight": 0.37,
        "molecular_weight": 0.30,
        "smiles_weight": 0.15,
        "target_weight": 0.18,

        "contrastive_weight": 0.35,
        "mol_ratio": 3/7,
        "kg_ratio": 4/7,
        "mol_temperature": 0.1,
        "kg_temperature": 0.2,
        "mol_aug_ratio": 0.1,
        "kg_aug_ratio": 0.3
    },
    "kegg": {
        "knowledge_weight": 0.38,
        "molecular_weight": 0.30,
        "smiles_weight": 0.12,
        "target_weight": 0.20,

        "contrastive_weight": 0.07,
        "mol_ratio": 0.65,
        "kg_ratio": 0.35,                
        "mol_temperature": 0.05,
        "kg_temperature": 0.13,
        "mol_aug_ratio": 0.16,
        "kg_aug_ratio": 0.22
    },
    "ogbl-biokg": {
        "knowledge_weight": 0.26,
        "molecular_weight": 0.25,
        "smiles_weight": 0.24,
        "target_weight": 0.25,

        "contrastive_weight": 0.1,
        "mol_ratio": 0.5,
        "kg_ratio": 0.5,
        "mol_temperature": 0.1,
        "kg_temperature": 0.2,
        "mol_aug_ratio": 0.1,
        "kg_aug_ratio": 0.2
    }
}

def get_optimal_weights(dataset_name):

    dataset_key = dataset_name.lower()
    for key in DATASET_OPTIMAL_WEIGHTS.keys():
        if dataset_key.endswith(key):
            return DATASET_OPTIMAL_WEIGHTS[key]
    
    print(f"Warning: No optimal weights found for dataset '{dataset_name}'. Using default weights.")
    return {
        "knowledge_weight": 0.25,
        "molecular_weight": 0.25,
        "smiles_weight": 0.25,
        "target_weight": 0.25,

        "contrastive_weight": 0.1,
        "mol_ratio": 0.5,
        "kg_ratio": 0.5,
        "mol_temperature": 0.1,
        "kg_temperature": 0.2,
        "mol_aug_ratio": 0.1,
        "kg_aug_ratio": 0.2
    }