//! Build small binary glTF files in memory.
use serde_json::{Value, json};

/// Add vertex data, indices and images before passing the scene description to [`Glb::finish`].
#[derive(Default)]
pub struct Glb {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Glb {
    fn view(&mut self, bytes: &[u8]) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        self.views.push(json!({
            "buffer": 0, "byteOffset": self.bytes.len(), "byteLength": bytes.len()
        }));
        self.bytes.extend(bytes);
        self.views.len() - 1
    }
    pub fn floats<const N: usize>(&mut self, values: &[[f32; N]]) -> usize {
        let bytes: Vec<u8> = values
            .as_flattened()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = self.view(&bytes);
        let mut accessor = json!({
            "bufferView": view, "componentType": 5126, "count": values.len(),
            "type": format!("VEC{N}")
        });
        // Include bounds for three-component vectors because glTF requires them for positions.
        if N == 3 {
            let edge = |pick: fn(f32, f32) -> f32| {
                std::array::from_fn::<_, 3, _>(|k| {
                    values.iter().map(|v| v[k]).reduce(pick).unwrap()
                })
            };
            accessor["min"] = json!(edge(f32::min));
            accessor["max"] = json!(edge(f32::max));
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }
    pub fn indices(&mut self, values: &[u16]) -> usize {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = self.view(&bytes);
        self.accessors.push(json!({
            "bufferView": view, "componentType": 5123, "count": values.len(), "type": "SCALAR"
        }));
        self.accessors.len() - 1
    }
    /// Adds `count` values encoded in `bytes`. Pass the glTF component type code in
    /// `component` and the shape name, such as `VEC3`, in `kind`.
    pub fn raw(&mut self, bytes: &[u8], count: usize, component: u32, kind: &str) -> usize {
        let view = self.view(bytes);
        self.accessors.push(json!({
            "bufferView": view, "componentType": component, "count": count, "type": kind
        }));
        self.accessors.len() - 1
    }
    /// Edits the JSON description of a data array. Panics if `id` is outside the accessor list.
    pub fn accessor(&mut self, id: usize) -> &mut Value {
        &mut self.accessors[id]
    }
    pub fn picture(&mut self, id: usize) -> &mut Value {
        &mut self.views[id]
    }
    pub fn png(&mut self, width: u32, pixels: &[[u8; 4]]) -> usize {
        let height = pixels.len() as u32 / width;
        let picture =
            image::RgbaImage::from_raw(width, height, pixels.as_flattened().to_vec()).unwrap();
        let mut bytes = std::io::Cursor::new(vec![]);
        picture
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        self.view(bytes.get_ref())
    }
    pub fn finish(self, mut scene: Value) -> Vec<u8> {
        scene["asset"] = json!({"version": "2.0"});
        scene["buffers"] = json!([{"byteLength": self.bytes.len()}]);
        scene["bufferViews"] = json!(self.views);
        scene["accessors"] = json!(self.accessors);
        let mut text = scene.to_string().into_bytes();
        text.resize(text.len().next_multiple_of(4), b' ');
        let mut data = self.bytes;
        data.resize(data.len().next_multiple_of(4), 0);
        let mut file = b"glTF".to_vec();
        for word in [2, 28 + text.len() + data.len(), text.len()] {
            file.extend((word as u32).to_le_bytes());
        }
        file.extend(b"JSON");
        file.extend(text);
        file.extend((data.len() as u32).to_le_bytes());
        file.extend(b"BIN\0");
        file.extend(data);
        file
    }
}
