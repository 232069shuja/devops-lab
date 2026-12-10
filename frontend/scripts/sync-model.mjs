// The trained model lives once, in ../model/lr_model.json. Copy it where Angular serves assets from.
import { copyFileSync, mkdirSync } from 'node:fs';
mkdirSync(new URL('../public/model/', import.meta.url), { recursive: true });
copyFileSync(new URL('../../model/lr_model.json', import.meta.url), new URL('../public/model/lr_model.json', import.meta.url));
console.log('model synced -> public/model/lr_model.json');
