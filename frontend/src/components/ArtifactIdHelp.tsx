/** The displayed reference retains the full UUID; it is not a new version. */
export function ArtifactIdHelp() {
  return <details className="dataset-caption"><summary>What do these IDs mean?</summary><p>DS = dataset · DSV = dataset version · TOK = tokenizer run · SEQ = sequence run · CFG = model configuration · RUN = training run · CKP = checkpoint · PRM = prompt version. Short references expand when a matching prefix exists in their scope. The full reference and saved ID stay unchanged. Dataset versions, configuration revisions and checkpoint steps mean different things.</p></details>;
}
