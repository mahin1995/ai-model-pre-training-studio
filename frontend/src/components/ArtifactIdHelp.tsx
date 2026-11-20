/** The displayed reference retains the full UUID; it is not a new version. */
export function ArtifactIdHelp() {
  return <details className="dataset-caption"><summary>What do these IDs mean?</summary><p>DSV = dataset version · TOK = tokenizer run · SEQ = sequence run · CFG = model configuration · RUN = training run · CKP = checkpoint · PRM = prompt version. Dropdowns show short references unique within that list. A reference may be longer in a different list or when another item has the same prefix; the full reference in source details and the saved ID stay unchanged. Dataset versions, configuration revisions and checkpoint steps mean different things.</p></details>;
}
