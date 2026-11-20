/** The displayed reference retains the full UUID; it is not a new version. */
export function ArtifactIdHelp() {
  return <details className="dataset-caption"><summary>What do these IDs mean?</summary><p>DSV = dataset version · TOK = tokenizer run · SEQ = sequence run · CFG = model configuration · RUN = training run · CKP = checkpoint · PRM = prompt version. IDs identify saved items; dataset versions, configuration revisions and checkpoint steps mean different things.</p></details>;
}
