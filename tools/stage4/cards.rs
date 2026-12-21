// Compiled separately by prepare_cards.py against a local Procgena checkout.
use procgena_tree::{Billboard, LodDetail, Skeleton, TreeOptions};
fn main() {
    let mut options = TreeOptions::default();
    options.leaves.rounded_normals = true;
    let specimen = Skeleton::generate(&options).unwrap();
    let stem = specimen
        .leaves
        .iter()
        .map(|l| l.parent.branch)
        .min()
        .unwrap();
    for name in ["single", "cross", "branch"] {
        let mut part = specimen.clone();
        part.leaves.retain(|l| l.parent.branch == stem);
        if name != "branch" {
            part.leaves.truncate(1);
            let leaf = &mut part.leaves[0];
            leaf.origin = Default::default();
            leaf.orientation = Default::default();
            leaf.size = 1.0;
        }
        options.leaves.billboard = if name == "single" {
            Billboard::Single
        } else {
            Billboard::Double
        };
        let m = part.mesh(&options, &LodDetail::default()).leaves;
        eprintln!("{} has {} quads", name, m.positions.len() / 4);
        assert!(m.positions.len() >= if name == "branch" { 16 } else { 4 });
        let data = serde_json::json!({"p":m.positions,"uv":m.uvs,"n":m.normals,"t":m.tangents,"i":m.indices});
        std::fs::write(format!("{name}.json"), data.to_string()).unwrap();
    }
}
